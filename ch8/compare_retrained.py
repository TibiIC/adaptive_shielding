"""Reported runs vs redeployments of the agents retrained with --finalization=disabled (retrained_nofinal/):
mean over seeds of unsafe steps per phase and of deadlock steps, per method and schedule."""
import glob
import os

import pandas as pd

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ch8_overnight")
V = os.path.join(R, "retrained_nofinal")


def phases(f):
    d = pd.read_csv(f)
    n = len(d)
    b = [0, n // 3, 2 * n // 3, n]
    out = {f"unsafe_{p}": int((1 - d.safe_step[(d.step >= a) & (d.step < e)]).sum())
           for p, a, e in zip(("nominal", "third2", "third3"), b[:-1], b[1:])}
    out["deadlock_steps"] = int(d.deadlock.sum())
    out["reward_mean"] = float(d.reward.mean())
    return out


if __name__ == "__main__":
    rows = []
    for f in sorted(glob.glob(os.path.join(V, "minepump*", "S*", "runs", "*.csv.gz"))):
        rel = os.path.relpath(f, V)
        sub, sched, _, name = rel.split(os.sep)
        method, seed = name[:-len(".csv.gz")].rsplit("_seed", 1)
        for src, path in (("reported", os.path.join(R, rel)), ("retrained", f)):
            rows.append(dict(phases(path), method=method, schedule=sched, seed=int(seed), agents=src))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(V, "comparison_per_seed.csv"), index=False)
    agg = df.groupby(["method", "schedule", "agents"]).mean(numeric_only=True).drop(columns="seed").round(1)
    agg.to_csv(os.path.join(V, "comparison.csv"))
    pd.set_option("display.width", 200)
    print(agg.unstack("agents").to_string())
