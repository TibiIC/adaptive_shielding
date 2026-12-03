"""Summary of the reruns under the 3 Dec semantics (v2/): per method and schedule, mean over seeds of unsafe steps per
third of the deployment, empty-legal-set steps, mean reward, and runs with >= 1 successful adaptation; next to the
same method under the overnight semantics with the retrained agents (retrained_nofinal/) where it exists."""
import glob
import json
import os

import pandas as pd

from ch8.compare_retrained import phases

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ch8_overnight")


def collect(root, tag):
    rows = []
    for f in glob.glob(os.path.join(root, "minepump*", "S*", "runs", "*.csv.gz")):
        sub, sched, _, name = os.path.relpath(f, root).split(os.sep)
        method, seed = name[:-len(".csv.gz")].rsplit("_seed", 1)
        j = f.replace(".csv.gz", ".json")
        reps = json.load(open(j)).get("repairs", []) if os.path.exists(j) else []
        rows.append(dict(phases(f), method=method, schedule=sched, seed=int(seed), semantics=tag,
                         adapted=int(any(r.get("to") for r in reps))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    v2 = collect(os.path.join(R, "v2"), "v2")
    v1 = collect(os.path.join(R, "retrained_nofinal"), "v1")
    v1 = v1[v1.method.isin(set(v2.method))]
    df = pd.concat([v2, v1], ignore_index=True)
    df.to_csv(os.path.join(R, "v2", "summary_per_seed.csv"), index=False)
    agg = df.groupby(["method", "schedule", "semantics"]).agg(
        n=("seed", "count"), unsafe_nominal=("unsafe_nominal", "mean"), unsafe_third2=("unsafe_third2", "mean"),
        unsafe_third3=("unsafe_third3", "mean"), deadlock_steps=("deadlock_steps", "mean"),
        reward_mean=("reward_mean", "mean"), adapted_runs=("adapted", "sum")).round(2)
    agg.to_csv(os.path.join(R, "v2", "summary.csv"))
    pd.set_option("display.width", 220)
    print(agg.to_string())
