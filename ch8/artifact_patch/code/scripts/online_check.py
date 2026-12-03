"""ch8 patch (D, Tibi 3 Dec): online check of a realisable candidate against the violation trace, under the
adaptation semantics the shield uses. The candidate is synthesised in the shield convention (assumptions G(phi)
with no next() and no system variable written as alw(phi)); the game restarts at the last trace state that
satisfies the initial conditions, replays the trace without its last state under rho_e & rho_s, and the reached
state must be in the winning region W with the last state's inputs allowed by rho_e.
SPEC_REPAIR_ONLINE_STRICT=1 (D'): W of the game in which the system must also keep the environment able to move,
so states the system "wins" only because the environment has no legal input do not count.
    python scripts/online_check.py <spec.spectra> <violation_trace.txt>   -> prints ONLINE_OK or ONLINE_FAIL <why>"""
import os
import re
import sys

import jpype

from spec_repair.config import PATH_TO_CLI, PATH_TO_JVM


def shield_dialect(text):
    sys_vars = re.findall(r"^\s*sys\s+\S+(?:\(.*?\))?\s+(\w+)\s*;", text, re.M)
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if re.match(r"\s*assumption\b", l) and i + 1 < len(lines):
            m = re.match(r"^(\s*)G\s*\((.*)\)\s*;\s*$", lines[i + 1])
            if m and "next(" not in m.group(2) and not any(re.search(rf"\b{v}\b", m.group(2)) for v in sys_vars):
                lines[i + 1] = f"{m.group(1)}alw({m.group(2)});"
    return "\n".join(lines) + "\n"


def read_trace(path):
    states = {}
    for t, (neg, var, k) in enumerate(re.findall(r"(not_)?holds_at\((\w+),(\d+),\w+\)", open(path).read())):
        states.setdefault(int(k), {})[var] = "false" if neg else "true"
    return [states[k] for k in sorted(states)]


def check(spec_path, trace_path):
    tmp = spec_path + ".shield.spectra"
    with open(tmp, "w") as f:
        f.write(shield_dialect(open(spec_path).read()))
    jpype.startJVM(PATH_TO_JVM, "--finalization=disabled", classpath=[PATH_TO_CLI])
    J = jpype.JClass
    J("java.lang.System").setOut(J("java.io.PrintStream")(J("java.io.OutputStream").nullOutputStream()))
    J("tau.smlab.syntech.jtlv.BDDPackage").setCurrPackage(J("tau.smlab.syntech.jtlv.BDDPackage").JTLV,
                                                          J("tau.smlab.syntech.jtlv.BDDPackage$BBDPackageVersion").DEFAULT)
    Env = J("tau.smlab.syntech.jtlv.Env")
    gi = J("tau.smlab.syntech.spectragameinput.SpectraInputProviderNoIDE")().getGameInput(tmp)
    J("tau.smlab.syntech.gameinputtrans.TranslationProvider").translate(
        gi, J("tau.smlab.syntech.gameinputtrans.translator.DefaultTranslators").getDefaultTranslators())
    model = J("tau.smlab.syntech.bddgenerator.BDDGenerator").generateGameModel(
        gi, J("tau.smlab.syntech.bddgenerator.BDDGenerator$TraceInfo").NONE, False,
        J("tau.smlab.syntech.gamemodel.PlayerModule$TransFuncType").SINGLE_FUNC, False)
    if os.environ.get("SPEC_REPAIR_ONLINE_STRICT") == "1":
        # D' (ch8, 3 Dec): environment dead ends are not wins for the system. Sys must keep the env able to move:
        # rho_s &= next(exists x'. rho_e). W is then the winning region of that game.
        env_primes = Env.getEmptySet()
        for f in model.getEnv().getAllFields():
            env_primes = env_primes.union(f.prime().support())
        alive = model.getEnv().trans().exist(env_primes)
        model.getSys().conjunctTrans(Env.prime(alive))
    game = J("tau.smlab.syntech.games.gr1.GR1Game")(model)
    if not game.checkRealizability():
        return "unrealisable in the shield convention"
    W = game.sysWinningStates()
    ini = model.getEnv().initial().and_(model.getSys().initial())
    env_trans = model.getEnv().trans()
    trans = env_trans.and_(model.getSys().trans())
    names = {str(f) for f in list(model.getEnv().getAllFields()) + list(model.getSys().getAllFields())}

    def assign(d, primed=False):
        b = Env.TRUE()
        for k, v in d.items():
            if k in names:
                x = Env.getBDDValue(k, v)
                b = b.and_(Env.prime(x) if primed else x)
        return b

    states = read_trace(trace_path)
    past, current = states[:-1], states[-1]
    env_names = {str(f) for f in model.getEnv().getAllFields()}
    start = next((t for t in range(len(past) - 1, -1, -1) if not ini.and_(assign(past[t])).isZero()), None)
    if start is None:
        return "no trace state satisfies the initial conditions"
    S = ini.and_(assign(past[start]))
    for t in range(start + 1, len(past)):
        S = Env.unprime(S.and_(trans).and_(assign(past[t], True)).exist(Env.globalUnprimeVars()))
        if S.isZero():
            return f"trace step {t} not allowed by rho_e & rho_s (restart at {start})"
    SW = S.and_(W)
    if SW.isZero():
        return f"current state not in W (restart at {start})"
    if SW.and_(env_trans).and_(assign({k: v for k, v in current.items() if k in env_names}, True)).isZero():
        return f"current input not allowed by rho_e (restart at {start})"
    return None


if __name__ == "__main__":
    why = check(sys.argv[1], sys.argv[2])
    print("ONLINE_OK" if why is None else f"ONLINE_FAIL {why}")
