import os
import time

import jpype
import jpype.imports

from spec_repair.config import PATH_TO_JVM, PATH_TO_EXECUTOR


def start_jvm():
    if not jpype.isJVMStarted():
        jpype.startJVM(PATH_TO_JVM, "-ea", *os.environ.get("CH8_JVM_ARGS", "").split(), classpath=[PATH_TO_EXECUTOR])
        System = jpype.JClass("java.lang.System")
        PrintStream = jpype.JClass("java.io.PrintStream")
        OutputStream = jpype.JClass("java.io.OutputStream")
        System.setOut(PrintStream(OutputStream.nullOutputStream()))


def _jmap(d):
    m = jpype.JClass("java.util.HashMap")()
    for k, v in d.items():
        m.put(str(k), str(v))
    return m


def _pymap(jm):
    return {str(e.getKey()): str(e.getValue()) for e in jm.entrySet()}


class Executor:
    def __init__(self, controller_dir):
        start_jvm()
        StaticController = jpype.JClass("tau.smlab.syntech.controller.StaticController")
        ControllerExecutor = jpype.JClass("tau.smlab.syntech.controller.executor.ControllerExecutor")
        self.ex = ControllerExecutor(StaticController(), str(controller_dir))

    def init(self, inputs):
        self.ex.initState(_jmap(inputs))

    def legal(self, inputs):
        return [_pymap(m) for m in self.ex.getAllLegalSystemOutputs(_jmap(inputs))]

    def commit(self, inputs, outputs):
        self.ex.updateState(_jmap(inputs), _jmap(outputs))

    def free(self):
        self.ex.free()


def _matches(proposed, legal_out):
    return all(legal_out.get(k) == v for k, v in proposed.items())


class StaticGR1Shield:
    """Nominal shield. Empty legal set -> pass the proposed output through, keep the stale controller state."""

    def __init__(self, controller_dir):
        self.controller_dir = controller_dir
        self.ex = None

    def reset(self, inputs):
        # No explicit free(): freeing executors corrupts JavaBDD reference counts (bdd_delref errors).
        self.ex = Executor(self.controller_dir)
        self.ex.init(inputs)
        self.history = [inputs]

    def _choose(self, ex, inputs, proposed):
        legal = ex.legal(inputs)
        if not legal:
            return None, False
        for out in legal:
            if _matches(proposed, out):
                return out, False
        return legal[0], True

    def step(self, inputs, proposed):
        out, override = self._choose(self.ex, inputs, proposed)
        if out is None:
            return dict(proposed), {"override": False, "deadlock": True, "adapted": False}
        self.ex.commit(inputs, out)
        self.history.append((inputs, {k: out[k] for k in proposed}))
        return out, {"override": override, "deadlock": False, "adapted": False}


class AdaptiveGR1Shield(StaticGR1Shield):
    """On an empty legal set: pause, take the first applicable precomputed adaptation of the current spec,
    reinitialise and replay the trace (D5), then shield the current step with the new controller."""

    def __init__(self, controller_dir, adaptations, spec_id="spec_0"):
        super().__init__(controller_dir)
        self.adaptations = adaptations
        self.spec_id0 = spec_id

    def reset(self, inputs):
        super().reset(inputs)
        self.spec_id = self.spec_id0
        self.current_dir = self.controller_dir
        self.repairs = []
        self.exhausted = set()

    def _replay(self, ex):
        mismatches, violations = 0, 0
        ex.init(self.history[0])
        for inputs, outputs in self.history[1:]:
            legal = ex.legal(inputs)
            if not legal:
                violations += 1
                continue
            out = next((o for o in legal if _matches(outputs, o)), None)
            if out is None:
                mismatches += 1
                out = legal[0]
            ex.commit(inputs, out)
        return mismatches, violations

    def _adapt(self, inputs, proposed):
        t0 = time.perf_counter()
        queue, tried = list(self.adaptations.get(self.spec_id, [])), []
        while queue:
            next_id, controller_dir = queue.pop(0)
            tried.append(next_id)
            ex = Executor(controller_dir)
            mismatches, violations = self._replay(ex)
            out, override = self._choose(ex, inputs, proposed)
            if out is None:
                queue.extend(self.adaptations.get(next_id, []))
                continue
            self.ex, self.spec_id, self.current_dir = ex, next_id, controller_dir
            rec = {"to": next_id, "tried": tried, "replay_mismatches": mismatches, "replay_violations": violations,
                   "adapt_seconds": time.perf_counter() - t0, "trace_len": len(self.history) - 1}
            self.repairs.append(rec)
            return out, override, rec
        return None, False, None

    def step(self, inputs, proposed):
        """Once no adaptation of the current spec applies, behave as the static shield of that spec."""
        out, override = self._choose(self.ex, inputs, proposed)
        info = {"override": override, "deadlock": False, "adapted": False}
        if out is None:
            info["deadlock"] = True
            if self.spec_id in self.exhausted:
                return dict(proposed), info
            out, override, rec = self._adapt(inputs, proposed)
            if out is None:
                # Loading candidates re-initialises the BDD factory: rebuild the current controller's state.
                self.ex = Executor(self.current_dir)
                self._replay(self.ex)
                self.exhausted.add(self.spec_id)
                self.repairs.append({"to": None, "exhausted_at_trace_len": len(self.history) - 1,
                                     "from": self.spec_id})
                info["repair"] = self.repairs[-1]
                return dict(proposed), info
            info.update(override=override, adapted=True, repair=rec)
        self.ex.commit(inputs, out)
        self.history.append((inputs, {k: out[k] for k in proposed}))
        return out, info


def _jenv():
    return jpype.JClass("tau.smlab.syntech.jtlv.Env")


def _state_field(ex):
    f = ex.ex.getClass().getDeclaredField("currentState")
    f.setAccessible(True)
    return f


class Game:
    """The game of a spec (initial conditions, rho_e & rho_s incl. auxiliary constraints, winning region W), as saved
    by ch8.synth_game next to the controller. Loaded after the controller, so the variable layout is shared."""

    def __init__(self, d):
        Env = _jenv()
        b = {n: Env.loadBDD(os.path.join(d, n + ".bdd")) for n in ("env_ini", "env_trans", "sys_ini", "sys_trans", "win")}
        self.ini = b["env_ini"].and_(b["sys_ini"])
        self.env_trans, self.win = b["env_trans"], b["win"]
        self.trans = b["env_trans"].and_(b["sys_trans"])

    @staticmethod
    def assign(values, primed=False):
        Env, b = _jenv(), _jenv().TRUE()
        for k, v in values.items():
            x = Env.getBDDValue(k, v)
            b = b.and_(Env.prime(x) if primed else x)
        return b

    def restart_replay(self, trace, inputs):
        """Restart at the last trace state satisfying theta_e & theta_s, replay the executed outputs under
        rho_e & rho_s (not the strategy), and require the reached state to be in W with `inputs` allowed by rho_e.
        trace: [(inputs_t, executed outputs_t)]. Returns (states in W, info) or (None, info)."""
        Env = _jenv()
        at = lambda t: self.assign(trace[t][0]).and_(self.assign(trace[t][1]))
        start = next((t for t in range(len(trace) - 1, -1, -1) if not self.ini.and_(at(t)).isZero()), None)
        if start is None:
            return None, {"restart": None, "fail": "no trace state satisfies the initial conditions"}
        S = self.ini.and_(at(start))
        for t in range(start + 1, len(trace)):
            nxt = self.assign(trace[t][0], True).and_(self.assign(trace[t][1], True))
            S = Env.unprime(S.and_(self.trans).and_(nxt).exist(Env.globalUnprimeVars()))
            if S.isZero():
                return None, {"restart": start, "fail": f"trace step {t} not allowed by rho_e & rho_s"}
        SW = S.and_(self.win)
        if SW.isZero():
            return None, {"restart": start, "fail": "current state not in W"}
        if SW.and_(self.env_trans).and_(self.assign(inputs, True)).isZero():
            return None, {"restart": start, "fail": "current input not allowed by rho_e"}
        return SW, {"restart": start}


class AdaptiveGR1ShieldV2(StaticGR1Shield):
    """Adaptation semantics of 3 Dec (replaces D5). On an empty legal set, for each precomputed adaptation in order
    (successors of failed ones appended): restart its game at the last trace state satisfying its initial
    conditions, replay the executed outputs under rho_e & rho_s, require the current state in W, then let its
    strategy take over (Zn = 0, first justice goal). If none applies, keep the old controller's exact state
    (static behaviour). The trace holds every executed step, including pass-through steps."""

    def __init__(self, controller_dir, adaptations, spec_id="spec_0", snapshot_dir=None):
        super().__init__(controller_dir)
        self.adaptations = adaptations
        self.spec_id0 = spec_id
        self.snapshot = os.path.join(snapshot_dir or "/tmp", f"ch8_state_{os.getpid()}.bdd")

    def reset(self, inputs):
        if not hasattr(self, "spec_id"):
            self.spec_id, self.current_dir, self.repairs, self.exhausted = self.spec_id0, self.controller_dir, [], set()
        self.ex = Executor(self.current_dir)
        self.ex.init(inputs)
        self.trace = []

    def _restore(self):
        self.ex = Executor(self.current_dir)
        _state_field(self.ex).set(self.ex.ex, _jenv().loadBDD(self.snapshot))

    def _adapt(self, inputs, proposed):
        t0 = time.perf_counter()
        _jenv().saveBDD(self.snapshot, _state_field(self.ex).get(self.ex.ex), False)
        queue, tried = list(self.adaptations.get(self.spec_id, [])), []
        while queue:
            next_id, d = queue.pop(0)
            ex = Executor(d)
            SW, info = Game(d).restart_replay(self.trace, inputs)
            tried.append({"to": next_id, **info})
            if SW is not None:
                zn = _jenv().getBDDValue("Zn", "0")
                _state_field(ex).set(ex.ex, SW.and_(zn) if zn is not None else SW)
                out, override = self._choose(ex, inputs, proposed)
                if out is not None:
                    self.ex, self.spec_id, self.current_dir = ex, next_id, d
                    rec = {"to": next_id, "tried": tried, "restart": info["restart"], "trace_len": len(self.trace),
                           "adapt_seconds": time.perf_counter() - t0}
                    self.repairs.append(rec)
                    return out, override, rec
                tried[-1]["fail"] = "strategy has no legal output"
            queue.extend(self.adaptations.get(next_id, []))
        self._restore()
        return None, False, {"to": None, "tried": tried, "from": self.spec_id, "trace_len": len(self.trace)}

    def step(self, inputs, proposed):
        out, override = self._choose(self.ex, inputs, proposed)
        info = {"override": override, "deadlock": False, "adapted": False}
        if out is None:
            info["deadlock"] = True
            if self.spec_id not in self.exhausted:
                out, override, rec = self._adapt(inputs, proposed)
                info["repair"] = rec
                if out is None:
                    self.exhausted.add(self.spec_id)
                    self.repairs.append(rec)
                else:
                    info.update(override=override, adapted=True)
        if out is None:
            executed = dict(proposed)
        else:
            self.ex.commit(inputs, out)
            executed = {k: out[k] for k in proposed}
        self.trace.append((inputs, executed))
        return (out if out is not None else executed), info
