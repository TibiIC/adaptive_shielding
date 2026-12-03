import argparse
import json
import os

import gymnasium as gym
import numpy as np

from ch8.gr1_shield import StaticGR1Shield, AdaptiveGR1Shield
from ch8.make_trace import to_asp
from env.seaquest import Seaquest

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ch8_overnight")
CONTROLLERS = os.path.join(R, "controllers", "seaquest")
ENV_KEYS = ["diver_at_depth1", "diver_at_depth2", "diver_at_depth3", "diver_at_depth4", "faster_rate", "reset_flag",
            "operational"] + [f"oxygen{i}" for i in range(7)] + [f"depth{i}" for i in range(5)]
SYS_KEYS = ["up", "down", "rescues1", "rescues2", "rescues3", "rescues4"]
UP, DOWN = [2, 6, 7, 10, 14, 15], [5, 8, 9, 13, 16, 17]


def proposed_of(action):
    return {"up": "true" if action in UP else "false", "down": "true" if action in DOWN else "false"}


def action_of(out, action):
    """As act_abstr in run_seaquest.py."""
    if (out["up"], out["down"]) == tuple(proposed_of(action).values()):
        return int(action)
    if out["up"] == "false" and out["down"] == "false":
        return 0
    return 2 if out["up"] == "true" else 5


def rescues(prev_inputs, inputs):
    """Rescue outputs forced by the rescue guarantees (used where no controller output exists)."""
    return {f"rescues{i}": "true" if prev_inputs[f"diver_at_depth{i}"] == "true" and inputs[f"diver_at_depth{i}"] == "false"
            else "false" for i in range(1, 5)}


class ContinualAdaptiveGR1Shield(AdaptiveGR1Shield):
    """Adaptive shield for one continuous deployment: a new episode (game-over) restarts the controller of the
    current (possibly adapted) spec from its initial state; adaptations made so far are kept."""

    def reset(self, inputs):
        if not hasattr(self, "spec_id"):
            return super().reset(inputs)
        StaticGR1Shield.__init__(self, self.current_dir)
        StaticGR1Shield.reset(self, inputs)


class GR1SeaquestWrapper(gym.Wrapper):
    def __init__(self, env, shield):
        super().__init__(env)
        self.shield = shield

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._inputs = {k: info[k] for k in ENV_KEYS}
        self.shield.reset(self._inputs)
        return obs, info

    def step(self, action):
        out, sinfo = self.shield.step(self._inputs, proposed_of(int(action)))
        safe = action_of(out, int(action))
        obs, r, term, trunc, info = self.env.step(safe)
        self._inputs = {k: info[k] for k in ENV_KEYS}
        info.update(sinfo)
        info["override"] = bool(safe != int(action))
        return obs, r, term, trunc, info


def make_seaquest(v1):
    return Seaquest(repeat=4, size=(84, 84), gray=True, noops=0, lives="reset", sticky=False,
                    initial_oxygen_depletion_rate=1, unexpected_violation=v1, max_episode_steps=108000)


def replay_trace(controller_dir, case="seaquest_v1"):
    """Replay the recorded violating trace through a controller, as the adaptive shield does at detection: per state,
    whether the legal set is empty and whether the recorded output is legal (else the first legal one is committed)."""
    meta = json.load(open(os.path.join(R, "adaptation", "case_study_3", case, "trace_meta.json")))
    from ch8.gr1_shield import Executor, _matches
    ex = Executor(controller_dir)
    tr = meta["trace"]
    ex.init(tr[0][0])
    rows = []
    for t, (inp, out) in enumerate(tr):
        legal = ex.legal(inp)
        m = next((o for o in legal if _matches(out, o)), None)
        rows.append({"t": t, "legal": len(legal), "recorded_legal": m is not None})
        if not legal:
            break
        ex.commit(inp, m or legal[0])
    return {"controller": os.path.basename(controller_dir), "violation_state": meta["violation_state"],
            "states": len(tr), "first_empty": next((r["t"] for r in rows if not r["legal"]), None),
            "first_mismatch": next((r["t"] for r in rows if not r["recorded_legal"]), None), "rows": rows}


def violating_trace(controller_dir, seed, post=3, policy="down", max_steps=2000):
    """Static shield of `controller_dir` on the v1 env until its first empty legal set, then `post` more states
    (unshielded). policy 'down' proposes DOWN every step (shortest trace); 'random' proposes random actions."""
    env = make_seaquest(v1=True)
    _, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    sh = StaticGR1Shield(controller_dir)
    inputs = {k: info[k] for k in ENV_KEYS}
    sh.reset(inputs)
    trace = [(inputs, {k: "false" for k in SYS_KEYS})]
    violation = None
    for t in range(max_steps):
        a = 5 if policy == "down" else int(rng.integers(0, 18))
        if violation is None:
            out, si = sh.step(inputs, proposed_of(a))
            if si["deadlock"]:
                violation = len(trace) - 1
        if violation is not None:
            out = dict(proposed_of(a), **rescues(trace[-2][0], inputs))
            if inputs["operational"] == "false" or all(inputs[f"oxygen{i}"] == "false" for i in range(7)):
                out.update(up="false", down="false")
        trace[-1] = (inputs, {k: out[k] for k in SYS_KEYS})
        if violation is not None and len(trace) - 1 - violation >= post:
            return trace, violation
        _, _, term, trunc, info = env.step(action_of(out, a))
        if term or trunc:
            return None, None
        inputs = {k: info[k] for k in ENV_KEYS}
        trace.append((inputs, {}))
    return None, None


def nominal_check(controller_dir, seeds, steps, policy="random", v1=False):
    """Static shield of `controller_dir` in the normal env (v1=False; should give 0) or the v1 env: count steps with
    an empty legal set."""
    res = []
    for seed in seeds:
        env = GR1SeaquestWrapper(make_seaquest(v1=v1), StaticGR1Shield(controller_dir))
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        dl, first, eps = 0, None, 0
        for t in range(steps):
            a = 5 if policy == "down" else int(rng.integers(0, 18))
            _, _, term, trunc, info = env.step(a)
            if info["deadlock"]:
                dl += 1
                first = t if first is None else first
            if term or trunc:
                eps += 1
                env.reset(seed=seed + 7919 * eps)
        res.append({"controller": os.path.basename(controller_dir), "v1": v1, "seed": seed, "policy": policy,
                    "deadlock_steps": dl, "first_deadlock": first, "episodes": eps + 1})
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["trace", "check", "probe", "replay"])
    p.add_argument("--controller", default=os.path.join(CONTROLLERS, "strong"))
    p.add_argument("--spec", default="env_specs/seaquest/submarine_boolean_64_92_strong.spectra")
    p.add_argument("--name", default="seaquest_v1")
    p.add_argument("--policy", default="down")
    p.add_argument("--post", type=int, default=3)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=3000)
    a = p.parse_args()
    if a.cmd == "replay":
        r = replay_trace(a.controller)
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}))
    elif a.cmd == "probe":
        for v1 in (False, True):
            for pol in ("random", "down"):
                for r in nominal_check(a.controller, range(a.seeds), a.steps, pol, v1=v1):
                    print(json.dumps(r))
    elif a.cmd == "check":
        for pol in ("random", "down"):
            for r in nominal_check(a.controller, range(a.seeds), a.steps, pol):
                print(json.dumps(r))
    else:
        best = None
        for s in range(a.seeds):
            tr, v = violating_trace(a.controller, s, a.post, a.policy)
            if tr is not None and (best is None or len(tr) < len(best[0])):
                best = (tr, v, s)
        tr, v, s = best
        d = os.path.join(R, "adaptation", "case_study_3", a.name)
        os.makedirs(d, exist_ok=True)
        with open(a.spec) as f, open(os.path.join(d, "original.spectra"), "w") as g:
            g.write(f.read())
        with open(os.path.join(d, "violation_trace_0.txt"), "w") as f:
            f.write(to_asp(tr))
        with open(os.path.join(d, "trace_meta.json"), "w") as f:
            json.dump({"seed": s, "policy": a.policy, "violation_state": v, "post": a.post, "states": len(tr),
                       "trace": tr}, f, indent=0)
        print("trace", a.name, "states", len(tr), "violation at state", v, "seed", s)
