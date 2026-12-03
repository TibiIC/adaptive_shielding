"""Why spec_v1_post3 blames the environment: (1) which variables each assumption's BDD constrains (unprimed =
current state, primed = next state) and whether the system can falsify an assumption by its own current output;
(2) along the post3 trace: game states, winning-region membership, the winning moves (all env inputs allowed by
rho_e, sys outputs with rho_s and successor in W) and the static controller's legal outputs when it replays the
trace.   python -m ch8.blame_env [spec] [case]"""
import json
import os
import re
import sys

import jpype

from ch8.minepump_common import controller
from spec_repair.config import PATH_TO_JVM

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ch8_overnight")


def load_model(path):
    jar = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "spectra_unrealizable_cores.jar")
    jpype.startJVM(PATH_TO_JVM, "--finalization=disabled", classpath=[jar])
    J = jpype.JClass
    J("tau.smlab.syntech.jtlv.BDDPackage").setCurrPackage(J("tau.smlab.syntech.jtlv.BDDPackage").JTLV,
                                                          J("tau.smlab.syntech.jtlv.BDDPackage$BBDPackageVersion").DEFAULT)
    gi = J("tau.smlab.syntech.spectragameinput.SpectraInputProviderNoIDE")().getGameInput(path)
    J("tau.smlab.syntech.gameinputtrans.TranslationProvider").translate(gi)
    return J("tau.smlab.syntech.bddgenerator.BDDGenerator").generateGameModel(
        gi, J("tau.smlab.syntech.bddgenerator.BDDGenerator$TraceInfo").ALL)


def names_by_line(path):
    lines, res = open(path).read().split("\n"), {}
    for k, l in enumerate(lines):
        m = re.match(r"\s*(assumption|guarantee)\s*--\s*(\S+)", l)
        if m:
            res[k + 2] = m.group(2)
    return res


if __name__ == "__main__":
    spec = sys.argv[1] if len(sys.argv) > 1 else "spec_v1_post3"
    case = sys.argv[2] if len(sys.argv) > 2 else "mp_v1_post3"
    path = os.path.join(controller(spec), "spec.spectra")
    model = load_model(path)
    J = jpype.JClass
    Env = J("tau.smlab.syntech.jtlv.Env")
    fields = list(model.getEnv().getAllFields()) + list(model.getSys().getAllFields())
    idx = {}
    for f in fields:
        for v in f.getDomain().vars():
            idx[int(v)] = str(f)
        for v in f.prime().getDomain().vars():
            idx[int(v)] = str(f) + "'"
    sys_names = {str(f) for f in model.getSys().getAllFields()}
    names = names_by_line(path)
    out = {"spec": spec, "vars": sorted(set(idx.values())), "sys_fields": sorted(sys_names), "assumptions": []}
    for bi in model.getEnvBehaviorInfo():
        b = bi.initial if bi.isInitial() else bi.safety if bi.isSafety() else bi.justice
        supp = sorted({idx.get(int(v), f"v{int(v)}") for v in b.support().toArray()})
        out["assumptions"].append({"bdd": str(Env.toNiceString(b)).replace("\n", " "),
                                   "kind": "ini" if bi.isInitial() else "safety" if bi.isSafety() else "justice",
                                   "support": supp,
                                   "sys_current": [v for v in supp if v in sys_names],
                                   "sys_next": [v[:-1] for v in supp if v.endswith("'") and v[:-1] in sys_names]})

    def assign(d, primed=False):
        b = Env.TRUE()
        for k, v in d.items():
            x = Env.getBDDValue(k, v)
            b = b.and_(Env.prime(x) if primed else x)
        return b

    rho_e, rho_s = model.getEnv().trans(), model.getSys().trans()
    # The system's same-step move falsifying rho_e: current state h & m & !pump, any next env input.
    for pump in ("false", "true"):
        s = assign({"highwater": "true", "methane": "true", "pump": pump})
        out[f"rho_e_satisfiable_from_HM_pump_{pump}"] = not rho_e.and_(s).isZero()

    game = J("tau.smlab.syntech.games.gr1.GR1Game")(model)
    out["realizable"] = bool(game.checkRealizability())
    W = game.sysWinningStates()
    aux = sorted(n for n in sys_names if n.startswith("PREV_aux") or "aux" in n)
    out["aux_fields"] = aux
    # Which current-state expression each PREV aux variable stores (from the aux constraint's support).
    aux_def = {}
    for bi in model.getAuxBehaviorInfo():
        b = bi.safety if bi.isSafety() else bi.initial
        if b is None:
            continue
        supp = sorted({idx.get(int(v), "?") for v in b.support().toArray()})
        prim = [v[:-1] for v in supp if v.endswith("'") and v[:-1] in aux]
        cur = [v for v in supp if not v.endswith("'") and v not in aux]
        if prim and bi.isSafety():
            aux_def[prim[0]] = {"support": supp, "bdd": str(Env.toNiceString(b))}
    out["aux_definitions"] = aux_def

    meta = json.load(open(os.path.join(R, "adaptation", "case_study_3", case, "trace_meta.json")))
    trace = meta["trace"]
    var_order = [str(f) for f in fields if not str(f).startswith("PREV_aux") and str(f) not in aux]

    def aux_vals(prev_state):
        vals = {}
        for a, d in aux_def.items():
            # PREV aux for a single boolean variable v: next(aux) <-> v. Read it off by evaluating the BDD.
            for cand in ("false", "true"):
                st = dict(prev_state)
                b = d and assign(st).and_(assign({a: cand}, primed=True)).and_(
                    [bi.safety for bi in model.getAuxBehaviorInfo() if bi.isSafety()
                     and any(idx.get(int(v)) == a + "'" for v in bi.safety.support().toArray())][0])
                if not b.isZero():
                    vals[a] = cand
        return vals

    states, prev = [], None
    for t, (inp, o) in enumerate(trace):
        st = dict(inp, pump=o["pump"])
        if prev is None:
            ini = model.getSys().initial().and_(assign(st))
            st.update({a: str(Env.getValueByDomain(ini.satOne(Env.globalUnprimeVars()), Env.getVar(a).getDomain())) for a in aux_def})
        else:
            st.update(aux_vals(prev))
        states.append(st)
        prev = st
    rows = []
    for t, st in enumerate(states):
        s = assign(st)
        in_w = not W.and_(s).isZero()
        env_moves = []
        for h in ("false", "true"):
            for m in ("false", "true"):
                xn = assign({"highwater": h, "methane": m}, primed=True)
                if rho_e.and_(s).and_(xn).isZero():
                    continue
                wins = []
                for p in ("false", "true"):
                    # Successor's aux values follow from s; quantify them out with rho_s.
                    succ = rho_s.and_(s).and_(xn).and_(assign({"pump": p}, primed=True)).and_(Env.prime(W))
                    if not succ.isZero():
                        wins.append(p)
                env_moves.append({"h'": h, "m'": m, "winning_pump'": wins})
        rows.append({"t": t, "state": {k: st[k] for k in ("highwater", "methane", "pump")},
                     "aux": {a: st[a] for a in aux_def}, "in_W": in_w,
                     "rho_e_has_successor": not rho_e.and_(s).isZero(), "env_moves": env_moves})
    out["trace_states"] = rows
    print(json.dumps(out, indent=1))
