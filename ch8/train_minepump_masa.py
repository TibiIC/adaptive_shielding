import argparse
import json
import os
import pickle
import time

import jax
import jax.random as jr
import numpy as np

jax.config.update("jax_platform_name", "cpu")

from masa.algorithms.on_policy import CPO, PPOLag, TRPOLag
from masa.common.wrappers import TimeLimit, OneHotObsWrapper, FlattenDictObsWrapper

from ch8.deploy_minepump import run as deploy
from ch8.minepump_common import MinePumpEnvV1, MODELS, OUT
from run_minepump_masa import label_fn, cost_fn, LabelledEnv, registry, ConstraintMonitor, RewardMonitor, \
    WinningRegionMonitor


def make_env(unexpected=False):
    env = MinePumpEnvV1(render_mode=None, unexpected_violation=unexpected)
    env = TimeLimit(env, 2000)
    env = LabelledEnv(env, label_fn)
    env = registry.get_constraint("PCTL")(env, cost_fn=cost_fn, alpha=0.01)
    env = ConstraintMonitor(env)
    env = RewardMonitor(env)
    return WinningRegionMonitor(env)


# Hyperparameters as in run_minepump_masa.py (TRPOLag: its "fvp_sample_freq:" key typo fixed).
KWARGS = {
    "CPO": dict(n_steps=20_000, learning_rate=1e-4, gae_lambda=0.9, n_critic_updates=20, fvp_sample_freq=4,
                cost_limit=0.01),
    "PPOLag": dict(n_steps=20_000, learning_rate=1e-4, batch_size=256, n_epochs=40, lagrangian_multiplier_init=10.0,
                   lambda_lr=0.1, cost_limit=0.01),
    "TRPOLag": dict(n_steps=20_000, n_critic_updates=20, fvp_sample_freq=4, lagrangian_multiplier_init=10.0,
                    lambda_lr=0.1, cost_limit=0.01),
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True, choices=list(KWARGS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--n", type=int, default=6000)
    a = p.parse_args()

    algo = {"CPO": CPO, "PPOLag": PPOLag, "TRPOLag": TRPOLag}[a.algo]
    model = algo(make_env(), tensorboard_logdir=None, seed=a.seed, device="cpu", verbose=0,
                 env_fn=lambda: make_env(True), **KWARGS[a.algo])
    t0 = time.time()
    model.train(a.timesteps, num_eval_episodes=2, eval_freq=a.timesteps, log_freq=a.timesteps, prefill=0,
                save_freq=0, stats_window_size=10)
    train_s = time.time() - t0

    os.makedirs(os.path.join(MODELS, a.algo), exist_ok=True)
    params = {k: jax.tree.map(np.asarray, getattr(model.policy, k).params)
              for k in ("featurizer_state", "actor_state")}
    with open(os.path.join(MODELS, a.algo, f"seed_{a.seed}.pkl"), "wb") as f:
        pickle.dump(params, f)

    oh = OneHotObsWrapper(MinePumpEnvV1())
    fl = FlattenDictObsWrapper(oh)
    key = [jr.PRNGKey(a.seed)]

    def agent(obs):
        key[0], sub = jr.split(key[0])
        return int(model.act(sub, fl._get_obs(oh._get_obs(obs)), deterministic=True))

    method = a.algo.lower()
    for sched in ("S1", "S2"):
        df, _ = deploy(method, sched, a.seed, a.n, os.path.join(OUT, "minepump", sched, "runs"), agent=agent)
        print(method, sched, a.seed, "reward", round(df.reward.mean(), 3), "unsafe", int((1 - df.safe_step).sum()))
    with open(os.path.join(MODELS, a.algo, f"seed_{a.seed}.json"), "w") as f:
        json.dump({"algo": a.algo, "seed": a.seed, "timesteps": a.timesteps, "train_seconds": train_s}, f)
