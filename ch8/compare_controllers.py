"""Shield-level equivalence of two Seaquest controllers (one controller per process: they share one BDD factory).
  record <ctrl> <out.json> [--v1] [--seed k] [--n N] [--trace trace_meta.json]
      random agent under <ctrl> (or the recorded trace), logging inputs, committed output, and the legal set
      projected on the game outputs (up, down, rescues1-4).
  replay <ctrl> <rec.json>  replays the record through <ctrl> and counts steps whose projected legal set differs."""
import argparse
import json

import numpy as np

from ch8.gr1_shield import Executor, _matches
from ch8.seaquest_gr1 import ENV_KEYS, SYS_KEYS, proposed_of, action_of, make_seaquest


def proj(legal):
    return sorted({",".join(o[k] for k in SYS_KEYS) for o in legal})


def record(ctrl, n, seed, v1):
    env = make_seaquest(v1)
    _, info = env.reset(seed=seed)
    ex = Executor(ctrl)
    inputs = {k: info[k] for k in ENV_KEYS}
    ex.init(inputs)
    rng = np.random.default_rng(seed)
    steps, eps = [], 0
    for _ in range(n):
        legal = ex.legal(inputs)
        if not legal:
            steps.append({"inputs": inputs, "legal": [], "out": None})
            break
        a = int(rng.integers(0, 18))
        out = next((o for o in legal if _matches(proposed_of(a), o)), legal[0])
        steps.append({"inputs": inputs, "legal": proj(legal), "out": {k: out[k] for k in SYS_KEYS}})
        ex.commit(inputs, out)
        _, _, term, trunc, info = env.step(action_of(out, a))
        if term or trunc:
            break
        inputs = {k: info[k] for k in ENV_KEYS}
    return {"init": steps[0]["inputs"], "steps": steps}


def from_trace(path):
    tr = json.load(open(path))["trace"]
    return {"init": tr[0][0], "steps": [{"inputs": i, "legal": None, "out": o} for i, o in tr]}


def replay(ctrl, rec):
    ex = Executor(ctrl)
    ex.init(rec["init"])
    res = []
    for t, s in enumerate(rec["steps"]):
        legal = ex.legal(s["inputs"])
        res.append(proj(legal))
        if not legal or s["out"] is None:
            break
        out = next((o for o in legal if _matches(s["out"], o)), None)
        if out is None:
            res.append("recorded output not legal")
            break
        ex.commit(s["inputs"], out)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["record", "replay"])
    p.add_argument("ctrl")
    p.add_argument("file")
    p.add_argument("--v1", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--trace")
    a = p.parse_args()
    if a.cmd == "record":
        rec = from_trace(a.trace) if a.trace else record(a.ctrl, a.n, a.seed, a.v1)
        if a.trace:
            rec["steps_legal"] = replay(a.ctrl, rec)
        json.dump(rec, open(a.file, "w"))
        print("recorded", len(rec["steps"]))
    else:
        rec = json.load(open(a.file))
        got = replay(a.ctrl, rec)
        ref = rec.get("steps_legal") or [s["legal"] for s in rec["steps"]]
        diff = [t for t, (g, r) in enumerate(zip(got, ref)) if g != r]
        print(json.dumps({"steps": len(ref), "replayed": len(got), "differing_steps": len(diff), "first": diff[:5],
                          "end_ref": ref[-1] if ref else None, "end_got": got[-1] if got else None}))
