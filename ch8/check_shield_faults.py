import glob
import os
import sys

import pandas as pd

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ch8_overnight")
SHIELDED = ("dqn_gr1_", "random_gr1_", "live_")


def fault(df):
    """Shield fault: before the first deadlock (no assumption violation detected yet), the committed action
    breaks g1/g2, or the first deadlock has no assumption violation (HM state or a1) before it."""
    dl = df[df.deadlock == 1].step
    t = int(dl.min()) if len(dl) else len(df)
    pre = df[df.step < t]
    if ((pre.g1 == 0) | (pre.g2 == 0)).any():
        return f"guarantee broken at {int(pre[(pre.g1 == 0) | (pre.g2 == 0)].step.iloc[0])} before first deadlock {t}"
    if len(dl) and pre.a2_violation.sum() == 0 and pre.a1_violation.sum() == 0 and df[df.step == t].a1_violation.sum() == 0:
        return f"deadlock at {t} without a prior assumption violation"
    return None


if __name__ == "__main__":
    bad = []
    for f in sorted(glob.glob(os.path.join(R, "minepump*", "S*", "runs", "*.csv.gz"))):
        name = os.path.basename(f)
        if not name.startswith(SHIELDED) or "chain" in name:
            continue
        why = fault(pd.read_csv(f))
        if why:
            bad.append((os.sep.join(f.split(os.sep)[-4:-2]), name.replace(".csv.gz", ""), why))
    for b in bad:
        print(*b)
    print("faulty", len(bad))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as fh:
            fh.writelines(f"{s}\t{n}\t{w}\n" for s, n, w in bad)
