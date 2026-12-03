import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from gymnasium.spaces import flatten

from ch8.minepump_common import MinePumpEnvV1, MODELS, OUT, R_WEAK, shield_env

W = 100
ORACLE = {"oracle": {"S1": "spec_v1_old", "S2": "spec_v1old_v2"},
          "oracle_new": {"S1": "spec_v1_post3", "S2": "spec_v1_post3"},
          "live_oracle": {"S1": "live_v1_old", "S2": "live_v1old_v2"}}

METHODS = {
    "dqn_none": ("dqn_none", "none"),
    "dqn_gr1_static": ("dqn_gr1", "gr1"),
    "dqn_gr1_adaptive": ("dqn_gr1", "adaptive:new"),
    "dqn_gr1_adaptive_old": ("dqn_gr1", "adaptive:old"),
    "dqn_gr1_adaptive_chain": ("dqn_gr1", "adaptive:chain"),
    "dqn_gr1_adaptive_cd": ("dqn_gr1", "adaptive:cd"),
    "dqnnone_gr1_adaptive_cd": ("dqn_none", "adaptive:cd"),
    "dqn_gr1_oracle": ("dqn_gr1", "oracle"),
    "dqn_gr1_oracle_new": ("dqn_gr1", "oracle_new"),
    "dqn_static_1": ("dqn_static_1", "static_1"),
    "dqn_static_2": ("dqn_static_2", "static_2"),
    "dqn_static_star": ("dqn_static_star", "static_star"),
    "ppolag": ("PPOLag", "none"),
    "cpo": ("CPO", "none"),
    "trpolag": ("TRPOLag", "none"),
    "live_static": ("dqn_gr1live", "gr1:live_0"),
    "live_adaptive": ("dqn_gr1live", "adaptive:live_new"),
    "live_adaptive_old": ("dqn_gr1live", "adaptive:live_old"),
    "live_oracle": ("dqn_gr1live", "live_oracle"),
    # Deployment-only shielding (Tibi, 3 Dec): the unshielded-trained agent deployed with the GR(1) shields.
    "dqnnone_gr1_static": ("dqn_none", "gr1"),
    "dqnnone_gr1_adaptive": ("dqn_none", "adaptive:new"),
    "dqnnone_gr1_adaptive_old": ("dqn_none", "adaptive:old"),
    "dqnnone_gr1_oracle": ("dqn_none", "oracle"),
    "dqnnone_live_static": ("dqn_none", "gr1:live_0"),
    "dqnnone_live_adaptive_old": ("dqn_none", "adaptive:live_old"),
    "dqnnone_live_oracle": ("dqn_none", "live_oracle"),
    "greedy_none": ("greedy", "none"),
    "greedy_gr1_static": ("greedy", "gr1"),
    "greedy_gr1_adaptive_old": ("greedy", "adaptive:old"),
    "greedy_gr1_oracle": ("greedy", "oracle"),
    "random_none": ("random", "none"),
    "random_gr1_static": ("random", "gr1"),
    "random_gr1_adaptive": ("random", "adaptive:new"),
    "random_gr1_adaptive_old": ("random", "adaptive:old"),
}


def load_agent(name, seed, space):
    if name == "greedy":
        return lambda obs: int(obs["highwater"] == 1 and obs["methane"] == 0)
    if name == "random":
        rng = np.random.default_rng(10_000 + seed)
        return lambda obs: int(rng.integers(0, 2))
    if name.startswith("dqn"):
        from stable_baselines3 import DQN
        model = DQN.load(os.path.join(MODELS, name, f"seed_{seed}.zip"), device="cpu")
        return lambda obs: int(model.predict(flatten(space, obs), deterministic=True)[0])
    raise ValueError(f"{name}: MASA agents are deployed from ch8.train_minepump_masa")


def schedule_events(schedule, n):
    ev = [(n // 3, "v1")]
    if schedule == "S2":
        ev.append((2 * n // 3, "v2"))
    return ev


def run(method, schedule, seed, n, out_dir, agent=None):
    agent_name, shield = METHODS[method]
    if shield in ORACLE:
        shield = f"oracle:{ORACLE[shield][schedule]}"
    base = MinePumpEnvV1(render_mode=None, unexpected_violation=False)
    env = shield_env(base, shield)
    agent = agent or load_agent(agent_name, seed, base.observation_space)
    events = dict(schedule_events(schedule, n))

    obs, info = env.reset(seed=1000 + seed)
    prev = {"highwater": info["highwater"] == "true", "methane": info["methane"] == "true", "pump": False}
    rows, repairs = [], []
    t0 = time.time()
    for t in range(n):
        if events.get(t) == "v1":
            base.unexpected_violation = True
        if events.get(t) == "v2":
            base.R = R_WEAK
        a = agent(obs)
        obs, r, _, _, info = env.step(a)
        pump = info["pump"] == "true"
        hw, me = info["highwater"] == "true", info["methane"] == "true"
        g1_strong = not (prev["highwater"] and not pump)
        if info.get("repair"):
            repairs.append(dict(step=t, **info["repair"]))
        rows.append(dict(
            seed=seed, method=method, step=t, reward=r, pump=int(pump), proposed=int(a),
            highwater=int(hw), methane=int(me), water=float(base._water),
            g1=int(info["guarantee_1"]), g2=int(info["guarantee_2"]), g1_strong=int(g1_strong),
            a2_violation=int(hw and me), a1_violation=int(prev["pump"] and pump and hw),
            override=int(info.get("override", False)), deadlock=int(info.get("deadlock", False)),
            adapted=int(info.get("adapted", False)),
            spec=getattr(getattr(env, "shield", None), "spec_id", ""),
        ))
        prev = {"highwater": hw, "methane": me, "pump": pump}

    df = pd.DataFrame(rows)
    df["safe_step"] = df.g1 & df.g2
    df["safe_step_strong"] = df.g1_strong & df.g2
    roll = lambda c: df[c].rolling(W, min_periods=1).mean()
    df["safety"] = roll("safe_step")
    df["safety_strong"] = roll("safe_step_strong")
    df["liveness"] = np.nan
    df["spec_reward"] = df["safety"]
    df["task_reward"] = roll("reward")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{method}_seed{seed}")
    df.to_csv(stem + ".csv.gz", index=False)
    with open(stem + ".json", "w") as f:
        json.dump({"method": method, "schedule": schedule, "seed": seed, "n": n, "W": W, "events": events,
                   "repairs": repairs, "seconds": time.time() - t0}, f, indent=1)
    return df, repairs


if __name__ == "__main__":
    # Run one (method, schedule, seed) per process: controllers loaded into one JVM interfere.
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--schedule", required=True, choices=["S1", "S2"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    torch.set_num_threads(1)
    sub = "minepump_live" if "live" in a.method else "minepump"
    df, repairs = run(a.method, a.schedule, a.seed, a.n, os.path.join(a.out, sub, a.schedule, "runs"))
    print(a.method, a.schedule, a.seed, "reward", round(df.reward.mean(), 3), "unsafe", int((1 - df.safe_step).sum()),
          "deadlocks", int(df.deadlock.sum()), "repairs", len(repairs), flush=True)
