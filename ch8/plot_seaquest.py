import glob
import os
import sys

import numpy as np
import pandas as pd

from ch8.plot_minepump import PALETTE, STYLES, band, plt

LABELS = {"ppo_none__none": "PPO, no shield", "ppo_static__static": "PPO(static-trained) + static shield",
          "ppo_static__adaptive-python": "PPO(static-trained) + adaptive (repo, Python)",
          "ppo_static__repaired": "PPO(static-trained) + repaired (oracle)",
          "ppo_static__naive": "PPO(static-trained) + naive shield", "ppo_static__none": "PPO(static-trained), shield removed"}
YVARS = {"cum_unsafe": "cumulative unsafe steps (oxygen out at depth)", "safety": "safety term (W=100)", "task_reward": "task reward, raw score per step (W=100)",
         "override_rate": "override rate (W=100)"}

if __name__ == "__main__":
    d, ckpt = sys.argv[1], sys.argv[2]
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(d, "S1", "runs", "*.csv.gz"))], ignore_index=True)
    df = df.sort_values(["method", "seed", "step"])
    df["cum_unsafe"] = df.groupby(["method", "seed"]).safe_step.transform(lambda v: (1 - v).cumsum())
    df["override_rate"] = df.groupby(["method", "seed"]).override.transform(lambda v: v.rolling(100, min_periods=1).mean())
    n = int(df.step.max()) + 1
    for y, lab in YVARS.items():
        fig, ax = plt.subplots(figsize=(8, 4.2))
        handles = {}
        methods = [m for m in LABELS if m in set(df.method)]
        for i, m in reversed(list(enumerate(methods))):
            x, mu, lo, hi = band(df[df.method == m], y)
            if y not in ("task_reward", "cum_unsafe"):
                lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
            ax.fill_between(x, lo, hi, color=PALETTE[i], alpha=0.12, linewidth=0)
            handles[i], = ax.plot(x, mu, color=PALETTE[i], ls=STYLES[i], lw=1.4,
                                  label=f"{LABELS[m]} (n={df[df.method == m].seed.nunique()})")
        ax.axvline(n // 3, color="grey", lw=0.8, ls="--")
        ax.set_xlabel("environment step (continuous, across game-overs)")
        ax.set_ylabel(lab)
        ax.set_title(f"Seaquest S1, agents at {ckpt} training steps (mid-training, preliminary)", fontsize=10)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(handles=[handles[i] for i in sorted(handles)], fontsize=7, frameon=False, loc="center left",
                  bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(d, f"seaquest_S1_{y}_ckpt{ckpt}.{ext}"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    rows = []
    for (m, s), g in df.groupby(["method", "seed"]):
        for name, p in (("before_v1", g[g.step < n // 3]), ("after_v1", g[g.step >= n // 3])):
            rows.append({"method": m, "seed": s, "phase": name, "unsafe_steps": int((1 - p.safe_step).sum()),
                         "game_overs": int(p.game_over.sum()), "score": p.reward.sum(), "override_rate": p.override.mean()})
    pd.DataFrame(rows).to_csv(os.path.join(d, f"summary_per_seed_ckpt{ckpt}.csv"), index=False)
    print(pd.DataFrame(rows).groupby(["method", "phase"])[["unsafe_steps", "game_overs", "score", "override_rate"]].mean())
