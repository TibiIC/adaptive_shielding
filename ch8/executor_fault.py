"""Executor-fault reproducer (Minepump static controller, nominal env, no assumption violations).
  record: random agent under the static shield, store (inputs, legal set, committed output) per step.
  replay: one JVM, one ControllerExecutor re-initialised per repetition (currentState reset by reflection);
          compare every legal set with the record; optional System.gc()+runFinalization() every K steps.
JVM flags via CH8_JVM_ARGS (e.g. --finalization=disabled)."""
import argparse
import json
import os
import threading
import time

import jpype
import numpy as np

from ch8.gr1_shield import Executor, _matches
from ch8.minepump_common import MinePumpEnvV1, ENV_KEYS, controller

LOGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ch8_overnight", "logs")


def canon(legal):
    return sorted(",".join(f"{k}={v}" for k, v in sorted(d.items())) for d in legal)


def record(spec, n, seed):
    env = MinePumpEnvV1(unexpected_violation=False)
    _, info = env.reset(seed=1000 + seed)
    ex = Executor(controller(spec))
    inputs = {k: info[k] for k in ENV_KEYS}
    ex.init(inputs)
    rng = np.random.default_rng(seed)
    steps = []
    for _ in range(n):
        legal = ex.legal(inputs)
        assert legal, "deadlock in the nominal env"
        prop = {"pump": "true" if rng.integers(0, 2) else "false"}
        out = next((o for o in legal if _matches(prop, o)), legal[0])
        steps.append({"inputs": inputs, "legal": canon(legal), "out": out})
        ex.commit(inputs, out)
        _, _, _, _, info = env.step(1 if out["pump"] == "true" else 0)
        inputs = {k: info[k] for k in ENV_KEYS}
    return {"spec": spec, "init": steps[0]["inputs"], "steps": steps}


def gc_thread(stop, period):
    """Background GC requests, so finalizers run concurrently with the executor (as natural GCs do)."""
    System = jpype.JClass("java.lang.System")
    while not stop.is_set():
        System.gc()
        time.sleep(period)


def replay(rec, reps, gc_every, bg_period=0.0):
    ex = Executor(controller(rec["spec"]))
    stop = threading.Event()
    if bg_period:
        threading.Thread(target=gc_thread, args=(stop, bg_period), daemon=True).start()
    field = ex.ex.getClass().getDeclaredField("currentState")
    field.setAccessible(True)
    System = jpype.JClass("java.lang.System")
    res = []
    for r in range(reps):
        field.set(ex.ex, None)
        first, mism, err, diff = None, 0, None, None
        try:
            ex.init(rec["init"])
            for t, s in enumerate(rec["steps"]):
                if gc_every and t % gc_every == 0:
                    System.gc()
                    System.runFinalization()
                got = canon(ex.legal(s["inputs"]))
                if got != s["legal"]:
                    mism += 1
                    if first is None:
                        first, diff = t, {"expected": s["legal"], "got": got}
                ex.commit(s["inputs"], s["out"])
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:160]}"
        res.append({"rep": r, "mismatch_steps": mism, "first_mismatch": first, "diff": diff, "error": err})
        if err:
            break
    stop.set()
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["record", "replay", "export"])
    p.add_argument("--spec", default="spec_0")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--gc", type=int, default=0)
    p.add_argument("--bg", type=float, default=0.0, help="background System.gc() period in seconds (0: off)")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    path = os.path.join(LOGS, f"executor_ref_{a.spec}_n{a.n}_s{a.seed}.json")
    if a.cmd == "export":
        with open(path) as f:
            rec = json.load(f)
        kv = lambda d: ";".join(f"{k}={v}" for k, v in d.items())
        with open(path.replace(".json", ".txt"), "w") as f:
            f.write(kv(rec["init"]) + "\n")
            for s in rec["steps"]:
                f.write("|".join([kv(s["inputs"]), kv(s["out"]), "#".join(s["legal"])]) + "\n")
        print("exported", path.replace(".json", ".txt"))
    elif a.cmd == "record":
        with open(path, "w") as f:
            json.dump(record(a.spec, a.n, a.seed), f)
        print("recorded", path)
    else:
        with open(path) as f:
            rec = json.load(f)
        t0 = time.time()
        res = replay(rec, a.reps, a.gc, a.bg)
        bad = [r for r in res if r["mismatch_steps"] or r["error"]]
        summary = {"tag": a.tag, "jvm_args": os.environ.get("CH8_JVM_ARGS", ""), "spec": a.spec, "n": a.n, "gc_every": a.gc, "bg_gc_period": a.bg,
                   "reps_run": len(res), "faulty_reps": len(bad), "first_faulty": bad[0] if bad else None,
                   "seconds": round(time.time() - t0, 1)}
        print(json.dumps(summary))
        with open(os.path.join(LOGS, "executor_fault.jsonl"), "a") as f:
            f.write(json.dumps(dict(summary, reps=res)) + "\n")
