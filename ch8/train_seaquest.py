import argparse
import json
import os
import sys
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.seaquest import Seaquest, ClipRewardWrapper
from helpers import linear_schedule
from wrappers.seaquest_shields import Naive_Shield, Static_Shield, Repaired_Shield, Adaptive_Shield
from wrappers.shield import ShieldWrapper

SHIELDS = {"none": None, "naive": Naive_Shield, "static": Static_Shield, "repaired": Repaired_Shield,
           "adaptive-python": Adaptive_Shield}


def make_env(seed, shield, max_steps=108000):
    # As make_env in run_seaquest.py (normal environment), without the JVM-backed shield.
    def _init():
        env = Seaquest(repeat=4, size=(84, 84), gray=True, noops=0, lives="reset", sticky=False,
                       initial_oxygen_depletion_rate=1, unexpected_violation=False, max_episode_steps=max_steps)
        if SHIELDS[shield] is not None:
            env = ShieldWrapper(env, SHIELDS[shield]())
        env = Monitor(env, info_keywords=("is_success",))
        env = ClipRewardWrapper(env)
        env.reset(seed=seed)
        return env
    return _init


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shield", required=True, choices=list(SHIELDS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=10_000_000)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    run_dir = os.path.join(a.out, f"ppo_{a.shield}_seed_{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    env = DummyVecEnv([make_env(a.seed, a.shield)])
    # Hyperparameters as in run_seaquest.py.
    model = PPO(policy="CnnPolicy", env=env, n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                ent_coef=0.01, vf_coef=1.0, learning_rate=linear_schedule(2.5e-4), clip_range=linear_schedule(0.1),
                max_grad_norm=0.5, stats_window_size=100, verbose=1, device="auto", seed=a.seed)
    print("device", model.device, torch.cuda.is_available() and torch.cuda.get_device_name(0), flush=True)
    t0 = time.time()
    model.learn(total_timesteps=a.timesteps,
                callback=CheckpointCallback(save_freq=1_000_000, save_path=run_dir, name_prefix="ckpt"))
    model.save(os.path.join(run_dir, "final"))
    rewards = [ep["r"] for ep in model.ep_info_buffer]
    with open(os.path.join(run_dir, "train.json"), "w") as f:
        json.dump({"shield": a.shield, "seed": a.seed, "timesteps": a.timesteps, "seconds": time.time() - t0,
                   "last_episode_rewards_clipped": rewards}, f)
