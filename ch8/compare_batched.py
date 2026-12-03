import glob
import os

import pandas as pd

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ch8_overnight")
rows = []
for f in sorted(glob.glob(os.path.join(R, "batched_runs_superseded", "S*", "*.csv.gz"))):
    sched, name = f.split(os.sep)[-2:]
    g = os.path.join(R, "minepump", sched, "runs", name)
    if not os.path.exists(g):
        continue
    a, b = pd.read_csv(f), pd.read_csv(g)
    diff = a.step[(a.pump.values != b.pump.values) | (a.deadlock.values != b.deadlock.values)]
    rows.append({"schedule": sched, "run": name.replace(".csv.gz", ""), "identical": diff.empty,
                 "first_diff_step": None if diff.empty else int(diff.iloc[0]), "n_diff": len(diff)})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(R, "logs", "batched_vs_isolated.csv"), index=False)
print(df.groupby("schedule").identical.agg(["sum", "count"]))
print(df[~df.identical].to_string())
