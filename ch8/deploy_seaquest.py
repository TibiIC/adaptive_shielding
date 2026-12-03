import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.seaquest import Seaquest
from wrappers.shield import ShieldWrapper
from ch8.train_seaquest import SHIELDS

W = 100


def find_oxygen_wrapper(env):
    e = env
    while e is not None:
        if type(e).__name__ == "OxygenWrapper":
            return e
        e = getattr(e, "_env", None) or getattr(e, "env", None)
    raise RuntimeError("OxygenWrapper not found")


def violation_v1(sq):
    """Oxygen-rate change (the repo's unexpected violation), switched on mid-deployment."""
    ow = find_oxygen_wrapper(sq)
    ow.unexpected_violation = True
    ow.lower_depletion_rate, ow.higher_depletion_rate = 1, 2
    ow.switching_oxygen_level, ow._switching_flag = 48, True
    sq._unexpected_violation = True


def make_shielded(sq, shield):
    """Python shields by name; GR(1) shields as gr1:<controller> or adaptive:<start>,<adapted 1>,<adapted 2>,...
    (controllers under results/ch8_overnight/controllers/seaquest; adaptations tried in order)."""
    if shield.startswith("gr1:") or shield.startswith("adaptive:"):
        from ch8.gr1_shield import StaticGR1Shield
        from ch8.seaquest_gr1 import CONTROLLERS, GR1SeaquestWrapper, ContinualAdaptiveGR1Shield
        kind, names = shield.split(":", 1)
        names = names.split(",")
        d = lambda n: os.path.join(CONTROLLERS, n)
        if kind == "gr1":
            return GR1SeaquestWrapper(sq, StaticGR1Shield(d(names[0])))
        return GR1SeaquestWrapper(sq, ContinualAdaptiveGR1Shield(d(names[0]), {names[0]: [(n, d(n)) for n in names[1:]]},
                                                                 spec_id=names[0]))
    return ShieldWrapper(sq, SHIELDS[shield]()) if SHIELDS[shield] else sq


def run(model_path, shield, schedule, seed, n, out_dir, label):
    sq = Seaquest(repeat=4, size=(84, 84), gray=True, noops=0, lives="reset", sticky=False,
                  initial_oxygen_depletion_rate=1, unexpected_violation=False, max_episode_steps=108000)
    env = make_shielded(sq, shield)
    model = PPO.load(model_path, device="cpu")
    events = {n // 3: "v1"}
    rng = np.random.default_rng(1000 + seed)

    def reset(k):
        # Random no-op starts (0-30, seeded): ALE Seaquest without sticky actions is otherwise deterministic.
        o, i = env.reset(seed=1000 + seed + 7919 * k)
        for _ in range(int(rng.integers(0, 31))):
            o, _, _, _, i = env.step(0)
        return o, i

    obs, info = reset(0)
    rows, episode, t0 = [], 0, time.time()
    for t in range(n):
        if events.get(t) == "v1":
            violation_v1(sq)
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(int(a))
        rows.append(dict(seed=seed, method=label, step=t, episode=episode, reward=float(r),
                         safe_step=int(bool(info.get("guarantee_1", True))), override=int(bool(info.get("override", False))),
                         deadlock=int(bool(info.get("deadlock", False))), adapted=int(bool(info.get("adapted", False))),
                         spec=getattr(getattr(env, "shield", None), "spec_id", ""),
                         oxygen=int(info["_oxygen_level"]), depth=int(info["_depth"]),
                         in_winning_region=int(bool(info["in_winning_region"])), game_over=int(term or trunc)))
        if term or trunc:
            episode += 1
            obs, info = reset(episode)
    df = pd.DataFrame(rows)
    roll = lambda c: df[c].rolling(W, min_periods=1).mean()
    df["safety"] = roll("safe_step")
    df["liveness"] = np.nan
    df["spec_reward"] = df["safety"]
    df["task_reward"] = roll("reward")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{label}_seed{seed}")
    df.to_csv(stem + ".csv.gz", index=False)
    repairs = getattr(getattr(env, "shield", None), "repairs", [])
    with open(stem + ".json", "w") as f:
        json.dump({"repairs": repairs, "model": model_path, "shield": shield, "schedule": schedule, "seed": seed, "n": n, "W": W,
                   "events": events, "episodes": episode + 1, "seconds": time.time() - t0}, f, indent=1)
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="PPO zip (a checkpoint is fine; record its step count in --label)")
    p.add_argument("--shield", required=True, help="Python shield name, gr1:<ctrl>, or adaptive:<start>,<adapted...>")
    p.add_argument("--schedule", default="S1", choices=["S1"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=30_000)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    df = run(a.model, a.shield, a.schedule, a.seed, a.n, os.path.join(a.out, a.schedule, "runs"), a.label)
    print(a.label, "steps", len(df), "episodes", df.episode.max() + 1, "unsafe", int((1 - df.safe_step).sum()),
          "reward", round(df.reward.sum(), 1))
