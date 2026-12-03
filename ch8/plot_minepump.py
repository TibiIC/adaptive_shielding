import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

OUT = os.environ.get("CH8_PLOT_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ch8_overnight", "minepump"))

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
STYLES = ["-", "--", "-", "-.", ":", "--", "-", "-."]
GROUPS = {
    "main": ["dqn_none", "dqn_gr1_static", "dqn_gr1_adaptive", "dqn_gr1_adaptive_old", "dqn_gr1_adaptive_chain",
             "dqn_gr1_oracle", "ppolag", "cpo"],
    "extras": ["trpolag", "dqn_static_1", "dqn_static_2", "dqn_static_star", "dqn_gr1_oracle_new"],
    "controllers": ["greedy_none", "greedy_gr1_static", "greedy_gr1_adaptive_old", "greedy_gr1_oracle", "random_none",
                    "random_gr1_static", "random_gr1_adaptive_old"],
}
LABELS = {
    "dqn_none": "DQN, no shield", "dqn_gr1_static": "DQN + static GR(1) (nominal)",
    "dqn_gr1_adaptive": "DQN + adaptive (artifact, new)", "dqn_gr1_adaptive_old": "DQN + adaptive (old spec_1)",
    "dqn_gr1_adaptive_chain": "DQN + adaptive (re-adapt chain)", "dqn_gr1_oracle": "DQN + oracle (old repaired)",
    "dqn_gr1_oracle_new": "DQN + oracle (new repaired)", "ppolag": "PPO-Lagrangian", "cpo": "CPO",
    "trpolag": "TRPO-Lagrangian", "dqn_static_1": "DQN + static_1", "dqn_static_2": "DQN + static_2",
    "dqn_static_star": "DQN + static_star", "random_none": "random, no shield",
    "random_gr1_static": "random + static GR(1)", "random_gr1_adaptive_old": "random + adaptive (old)",
    "greedy_none": "greedy scripted, no shield", "greedy_gr1_static": "greedy + static GR(1)",
    "greedy_gr1_adaptive_old": "greedy + adaptive (old spec_1)", "greedy_gr1_oracle": "greedy + oracle (old repaired)",
}
YVARS = {"spec_reward": "spec reward (safety term, window W=100)",
         "safety_strong": "safety vs nominal guarantees (W=100)",
         "task_reward": "task reward (mean per step, W=100)",
         "override_rate": "override rate (W=100)",
         "deadlock_rate": "deadlock / pass-through rate (W=100)"}
COLS = ["seed", "method", "step", "safety", "liveness", "spec_reward", "task_reward", "override", "deadlock"]


def load(schedule):
    dfs, meta = [], []
    for f in sorted(glob.glob(os.path.join(OUT, schedule, "runs", "*.csv.gz"))):
        dfs.append(pd.read_csv(f))
        with open(f.replace(".csv.gz", ".json")) as g:
            meta.append(json.load(g))
    return (pd.concat(dfs, ignore_index=True) if dfs else None), meta


def band(df, col):
    g = df.groupby("step")[col]
    m, se, n = g.mean(), g.sem(), g.count()
    h = se * stats.t.ppf(0.975, np.maximum(n - 1, 1))
    return m.index.values, m.values, (m - h).values, (m + h).values


def plot(df, events, schedule, group, ycol):
    methods = [m for m in GROUPS[group] if m in set(df.method)]
    if not methods:
        return
    fig, ax = plt.subplots(figsize=(8, 4.2))
    handles = {}
    for i, m in reversed(list(enumerate(methods))):
        x, y, lo, hi = band(df[df.method == m], ycol)
        if ycol != "task_reward":
            lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
        n = df[df.method == m].seed.nunique()
        ax.fill_between(x, lo, hi, color=PALETTE[i], alpha=0.12, linewidth=0)
        handles[i], = ax.plot(x, y, color=PALETTE[i], ls=STYLES[i], lw=1.6, label=f"{LABELS.get(m, m)} (n={n})")
    for t in events:
        ax.axvline(t, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("environment step (one continuous deployment, no resets)")
    ax.set_ylabel(YVARS[ycol])
    ax.set_title(f"Minepump, {schedule}: {YVARS[ycol].split(' (')[0]} (mean, 95% CI over seeds)", fontsize=10)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[handles[i] for i in sorted(handles)], fontsize=7, frameon=False, loc="center left",
              bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    d = os.path.join(OUT, schedule)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(d, f"minepump_{schedule}_{ycol}_{group}.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary(df, meta, events, schedule):
    bounds = [0] + list(events) + [int(df.step.max()) + 1]
    names = ["nominal", "after_v1", "after_v2"][:len(bounds) - 1]
    rows = []
    for (m, s), g in df.groupby(["method", "seed"]):
        r = {"method": m, "seed": s}
        for name, a, b in zip(names, bounds[:-1], bounds[1:]):
            p = g[(g.step >= a) & (g.step < b)]
            r[f"{name}_unsafe_steps"] = int((1 - p.safe_step).sum())
            r[f"{name}_unsafe_steps_strong"] = int((1 - p.safe_step_strong).sum())
            r[f"{name}_reward_mean"] = p.reward.mean()
            r[f"{name}_override_rate"] = p.override.mean()
            r[f"{name}_deadlock_steps"] = int(p.deadlock.sum())
            r[f"{name}_a2_violations"] = int(p.a2_violation.sum())
            r[f"{name}_a1_violations"] = int(p.a1_violation.sum())
        dl = g[g.deadlock == 1].step
        r["first_deadlock_step"] = int(dl.min()) if len(dl) else None
        mm = next((x for x in meta if x["method"] == m and x["seed"] == s), {})
        reps = [x for x in mm.get("repairs", []) if x.get("to")]
        r["n_adaptations"] = len(reps)
        r["adaptation_steps"] = ";".join(str(x["step"]) for x in reps)
        r["adaptation_chain"] = ";".join(x["to"] for x in reps)
        r["adapt_wall_seconds_total"] = sum(x["adapt_seconds"] for x in reps)
        r["replay_mismatches"] = sum(x["replay_mismatches"] for x in reps)
        r["replay_violations"] = sum(x["replay_violations"] for x in reps)
        ex = [x for x in mm.get("repairs", []) if not x.get("to")]
        r["adaptations_exhausted_at_step"] = ex[0]["step"] if ex else None
        rows.append(r)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(OUT, schedule, "summary_per_seed.csv"), index=False)
    num = per_seed.drop(columns=["seed", "adaptation_steps", "adaptation_chain"]).groupby("method")
    agg = num.mean(numeric_only=True).add_suffix("_mean").join(num.sem(numeric_only=True).add_suffix("_se"))
    agg.insert(0, "n_seeds", per_seed.groupby("method").seed.nunique())
    agg.to_csv(os.path.join(OUT, schedule, "summary.csv"))
    return agg


if __name__ == "__main__":
    for schedule in ("S1", "S2"):
        df, meta = load(schedule)
        if df is None:
            continue
        n = int(df.step.max()) + 1
        events = [n // 3] + ([2 * n // 3] if schedule == "S2" else [])
        df = df.sort_values(["method", "seed", "step"])
        for c in ("override", "deadlock"):
            df[f"{c}_rate"] = df.groupby(["method", "seed"])[c].transform(lambda v: v.rolling(100, min_periods=1).mean())
        df[COLS].to_csv(os.path.join(OUT, schedule, f"minepump_{schedule}_steps.csv.gz"), index=False)
        for group in GROUPS:
            for ycol in YVARS:
                plot(df, events, schedule, group, ycol)
        agg = summary(df, meta, events, schedule)
        print(schedule, agg.shape, sorted(set(df.method)))
