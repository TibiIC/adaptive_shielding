import argparse
import json
import os
import time

import torch
from gymnasium.wrappers import TimeLimit, FlattenObservation
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from ch8.minepump_common import MinePumpEnvV1, MODELS, shield_env


def make_env(seed, shield):
    def _init():
        env = MinePumpEnvV1(render_mode=None, unexpected_violation=False)
        env = shield_env(env, "gr1:live_0" if shield == "gr1live" else shield)
        env = TimeLimit(env, max_episode_steps=2000)
        env = FlattenObservation(env)
        env = Monitor(env, info_keywords=("is_success",))
        env.reset(seed=seed)
        return env
    return _init


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shield", required=True, choices=["none", "gr1", "gr1live", "static_1", "static_2", "static_star"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=200_000)
    a = p.parse_args()
    torch.set_num_threads(1)

    out = os.path.join(MODELS, f"dqn_{a.shield}")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"seed_{a.seed}")
    if os.path.exists(path + ".zip"):
        print("exists", path)
        raise SystemExit(0)

    env = DummyVecEnv([make_env(a.seed, a.shield)])
    # Hyperparameters as in run_minepump.py.
    model = DQN(
        policy="MlpPolicy", env=env, learning_rate=1e-3, buffer_size=100_000, learning_starts=10_000,
        batch_size=256, gamma=0.99, train_freq=4, target_update_interval=1_000, exploration_fraction=0.2,
        exploration_initial_eps=1.0, exploration_final_eps=0.05, policy_kwargs=dict(net_arch=[64, 64]),
        max_grad_norm=0.5, stats_window_size=10, verbose=0, device="cpu", seed=a.seed,
    )
    t0 = time.time()
    model.learn(total_timesteps=a.timesteps)
    model.save(path)
    rewards = [ep["r"] for ep in model.ep_info_buffer]
    with open(path + ".json", "w") as f:
        json.dump({"shield": a.shield, "seed": a.seed, "timesteps": a.timesteps, "seconds": time.time() - t0,
                   "last_episode_rewards": rewards}, f)
    print("saved", path, f"{time.time() - t0:.0f}s")
