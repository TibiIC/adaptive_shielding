import glob
import os

import numpy as np
import pandas as pd

from ch8.plot_minepump import PALETTE, STYLES, band, plt

R = os.environ.get("CH8_PLOT_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ch8_overnight"))
W, TAU = 100, 10.0
REUSED = ["dqn_none", "ppolag", "cpo"]
METHODS = ["dqn_none", "live_static", "live_adaptive", "live_adaptive_old", "live_oracle", "ppolag", "cpo"]
LABELS = {"dqn_none": "DQN, no shield", "live_static": "DQN + static GR(1) (nominal live spec)",
          "live_adaptive": "DQN + adaptive (artifact, new)", "live_adaptive_old": "DQN + adaptive (old-style repair)",
          "live_oracle": "DQN + oracle (old-style repaired)", "ppolag": "PPO-Lagrangian", "cpo": "CPO"}
YVARS = {"safety": "safety term (W=100)", "liveness": f"liveness term: exp(-age/τ), τ={TAU:g} (W=100)",
         "spec_reward": "spec reward = safety × liveness (W=100)", "task_reward": "task reward (mean per step, W=100)"}
SEEDS = range(10)


def liveness(hw):
    age, out = 0, np.empty(len(hw))
    for i, h in enumerate(hw):
        age = age + 1 if h else 0
        out[i] = np.exp(-age / TAU)
    return out


def load(schedule):
    files = glob.glob(os.path.join(R, "minepump_live", schedule, "runs", "*.csv.gz"))
    files += [f for m in REUSED for s in SEEDS for f in [os.path.join(R, "minepump", schedule, "runs", f"{m}_seed{s}.csv.gz")]
              if os.path.exists(f)]
    dfs = []
    for f in files:
        d = pd.read_csv(f)
        d["live_step"] = liveness(d.highwater.values)
        d["liveness"] = d.live_step.rolling(W, min_periods=1).mean()
        d["spec_reward"] = d.safety * d.liveness
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def plot(df, schedule, ycol, events):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    handles = {}
    methods = [m for m in METHODS if m in set(df.method)]
    for i, m in reversed(list(enumerate(methods))):
        x, y, lo, hi = band(df[df.method == m], ycol)
        if ycol != "task_reward":
            lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
        ax.fill_between(x, lo, hi, color=PALETTE[i], alpha=0.12, linewidth=0)
        handles[i], = ax.plot(x, y, color=PALETTE[i], ls=STYLES[i], lw=1.6,
                              label=f"{LABELS[m]} (n={df[df.method == m].seed.nunique()})")
    for t in events:
        ax.axvline(t, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("environment step (one continuous deployment, no resets)")
    ax.set_ylabel(YVARS[ycol])
    ax.set_title(f"Minepump (liveness spec), {schedule}: mean, 95% CI over seeds", fontsize=10)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[handles[i] for i in sorted(handles)], fontsize=7, frameon=False, loc="center left",
              bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(R, "minepump_live", schedule, f"minepump_live_{schedule}_{ycol}.{ext}"), dpi=150,
                    bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for schedule in ("S1", "S2"):
        if not glob.glob(os.path.join(R, "minepump_live", schedule, "runs", "*.csv.gz")):
            continue
        df = load(schedule)
        n = int(df.step.max()) + 1
        events = [n // 3] + ([2 * n // 3] if schedule == "S2" else [])
        df[["seed", "method", "step", "safety", "liveness", "spec_reward", "task_reward", "override", "deadlock"]].to_csv(
            os.path.join(R, "minepump_live", schedule, f"minepump_live_{schedule}_steps.csv.gz"), index=False)
        for y in YVARS:
            plot(df, schedule, y, events)
        bounds = [0] + events + [n]
        rows = []
        for (m, s), g in df.groupby(["method", "seed"]):
            r = {"method": m, "seed": s}
            for name, a, b in zip(["nominal", "after_v1", "after_v2"], bounds[:-1], bounds[1:]):
                p = g[(g.step >= a) & (g.step < b)]
                r.update({f"{name}_unsafe_steps": int((1 - p.safe_step).sum()), f"{name}_liveness": p.live_step.mean(),
                          f"{name}_spec_reward": (p.safe_step * p.live_step).mean(), f"{name}_reward": p.reward.mean(),
                          f"{name}_deadlock_steps": int(p.deadlock.sum())})
            rows.append(r)
        per = pd.DataFrame(rows)
        per.to_csv(os.path.join(R, "minepump_live", schedule, "summary_per_seed.csv"), index=False)
        agg = per.drop(columns="seed").groupby("method").agg(["mean", "sem"])
        agg.to_csv(os.path.join(R, "minepump_live", schedule, "summary.csv"))
        print(schedule, sorted(set(df.method)))
