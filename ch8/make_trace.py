import argparse
import json
import os

import numpy as np

from ch8.gr1_shield import StaticGR1Shield
from ch8.minepump_common import MinePumpEnvV1, R_WEAK, controller, OUT


def _is_violation(kind, trace, inputs):
    if kind == "a2":
        return inputs["highwater"] == "true" and inputs["methane"] == "true"
    return len(trace) >= 2 and trace[-2][1]["pump"] == "true" and trace[-1][1]["pump"] == "true" \
        and inputs["highwater"] == "true"


def violating_trace(spec, v1, v2, kind, seed, max_steps=300, post=3, violations=1, flag=False):
    """Random agent under the static shield of `spec` until its first assumption violation (of `kind`); then the
    methane-first rule (no pump after methane, pump after highwater, else random) until `violations` violating
    states, plus `post` states after the last one. Returns the shield-view trace [(inputs, outputs)] or None."""
    env = MinePumpEnvV1(unexpected_violation=v1, R=R_WEAK if v2 else 6.0)
    _, info = env.reset(seed=seed)
    sh = StaticGR1Shield(controller(spec))
    inputs = {k: info[k] for k in ("highwater", "methane")}
    sh.reset(inputs)
    rng = np.random.default_rng(seed)
    rec = lambda inp, out: dict({"pump": out["pump"]}, **({"flag": out.get("flag", inp["highwater"])} if flag else {}))
    trace = [(inputs, rec(inputs, {"pump": "false", "flag": "false"}))]
    shielded, seen, last = True, 0, None
    for _ in range(max_steps):
        proposed = {"pump": "true" if rng.integers(0, 2) else "false"}
        if shielded:
            out, si = sh.step(inputs, proposed)
            if si["deadlock"]:
                shielded = False
                if kind == "any":
                    seen, last = 1, len(trace)
                elif kind == "a2":
                    if not _is_violation(kind, trace, trace[-1][0]):
                        return None
                    seen, last = 1, len(trace) - 1
        if not shielded:
            prev = trace[-1][0]
            out = {"pump": "false" if prev["methane"] == "true" else "true" if prev["highwater"] == "true"
                   else proposed["pump"], "flag": inputs["highwater"]}
            if kind != "any" and _is_violation(kind, trace, inputs):
                seen, last = seen + 1, len(trace)
        trace.append((inputs, rec(inputs, out)))
        if seen >= violations and len(trace) - 1 - last >= post:
            return trace
        _, _, _, _, info = env.step(1 if out["pump"] == "true" else 0)
        inputs = {k: info[k] for k in ("highwater", "methane")}
    return None


def to_asp(trace, name="trace_name_0"):
    lines = []
    for i, (inp, out) in enumerate(trace):
        for k, v in list(inp.items()) + list(out.items()):
            lines.append(f"{'' if v == 'true' else 'not_'}holds_at({k},{i},{name}).")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--kind", choices=["a1", "a2", "any"], required=True)
    p.add_argument("--v1", action="store_true")
    p.add_argument("--v2", action="store_true")
    p.add_argument("--name", required=True)
    p.add_argument("--seeds", type=int, default=3000)
    p.add_argument("--post", type=int, default=3)
    p.add_argument("--violations", type=int, default=1)
    p.add_argument("--flag", action="store_true")
    a = p.parse_args()
    best = None
    for s in range(a.seeds):
        tr = violating_trace(a.spec, a.v1, a.v2, a.kind, s, post=a.post, violations=a.violations, flag=a.flag)
        if tr and (best is None or len(tr) < len(best[1])):
            best = (s, tr)
    seed, tr = best
    d = os.path.join(OUT, "adaptation", "case_study_3", a.name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(controller(a.spec), "spec.spectra")) as f:
        spec_text = f.read()
    with open(os.path.join(d, "original.spectra"), "w") as f:
        f.write(spec_text)
    with open(os.path.join(d, "violation_trace_0.txt"), "w") as f:
        f.write(to_asp(tr))
    with open(os.path.join(d, "trace_meta.json"), "w") as f:
        json.dump({"post": a.post, "violations": a.violations, "from_spec": a.spec, "kind": a.kind, "v1": a.v1, "v2": a.v2, "env_seed": seed, "states": len(tr),
                   "trace": tr}, f, indent=1)
    print(a.name, "seed", seed, "states", len(tr))
    for i, (inp, out) in enumerate(tr):
        print(i, inp, out)
