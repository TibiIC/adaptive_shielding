"""Compare the --finalization=disabled reruns (executor_validation/) with the reported runs, step by step."""
import glob
import os

import pandas as pd

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ch8_overnight")
V = os.path.join(R, "executor_validation")
COLS = ["pump", "proposed", "override", "deadlock", "adapted", "spec", "safe_step", "highwater", "methane"]

if __name__ == "__main__":
    rows = []
    for f in sorted(glob.glob(os.path.join(V, "minepump*", "S*", "runs", "*.csv.gz"))):
        rel = os.path.relpath(f, V)
        a, b = pd.read_csv(os.path.join(R, rel)), pd.read_csv(f)
        cols = [c for c in COLS if c in a and c in b]
        diff = (a[cols].astype(object).fillna("").astype(str).values != b[cols].astype(object).fillna("").astype(str).values).any(axis=1)
        first = int(diff.argmax()) if diff.any() else None
        rows.append({"run": rel, "identical": not diff.any(), "first_diff_step": first,
                     "differing_cols": ",".join(c for c in cols if (a[c].astype(object).fillna("").astype(str) != b[c].astype(object).fillna("").astype(str)).any()),
                     "unsafe_reported": int((1 - a.safe_step).sum()), "unsafe_rerun": int((1 - b.safe_step).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(V, "comparison.csv"), index=False)
    print(len(df), "runs compared;", int(df.identical.sum()), "identical")
    print(df[~df.identical].to_string(index=False))
