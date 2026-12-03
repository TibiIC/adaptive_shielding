import os
import sys

import gymnasium as gym

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.minepump import MinePumpEnvV1
from wrappers.minepump_shields import Static_Shield_1, Static_Shield_2, Static_Shield_Star
from wrappers.shield import ShieldWrapper

OUT = os.path.join(ROOT, "results", "ch8_overnight")
# CH8_SEMANTICS=v2 (3 Dec): controllers synthesised by ch8.synth_game (env-only invariants as alw, game saved) and
# the restart-and-replay adaptation (AdaptiveGR1ShieldV2). Default v1: the overnight setup.
SEMANTICS = os.environ.get("CH8_SEMANTICS", "v1")
CONTROLLERS = os.path.join(OUT, "controllers_v2" if SEMANTICS == "v2" else "controllers", "minepump")
MODELS = os.environ.get("CH8_MODELS", os.path.join(OUT, "models", "minepump"))
ENV_KEYS = ["highwater", "methane"]

# Violation 2: weaker pump (removal per step R: 6 -> R_WEAK), breaks assumption1_1.
R_WEAK = 4.0

# Precomputed adaptation chains: current spec -> candidate next specs (controller dir names).
ADAPT_VARIANTS = {
    "new": {"spec_0": ["spec_v1_post3"], "spec_v1_post3": ["spec_v1v2_new"]},
    "old": {"spec_0": ["spec_v1_old"], "spec_v1_old": ["spec_v1old_v2"]},
    "cd": {"spec_0": ["spec_v1_cd"], "spec_v1_cd": ["spec_v1cd_v2"]},
    "chain": {"spec_0": ["spec_v1_post3"], "spec_v1_post3": ["chain_1_0", "chain_1_1", "chain_1_2", "chain_1_3"],
              "chain_1_0": ["chain_2_0", "chain_2_1", "chain_2_2", "chain_2_3"]},
    "live_new": {"live_0": ["live_v1_new"], "live_v1_new": ["live_v1new_v2"]},
    "live_old": {"live_0": ["live_v1_old"], "live_v1_old": ["live_v1old_v2"]},
}


def controller(name):
    return os.path.join(CONTROLLERS, name)


def adaptations(variant):
    return {k: [(d, controller(d)) for d in v if os.path.isdir(controller(d))] for k, v in ADAPT_VARIANTS[variant].items()}


class GR1ShieldWrapper(gym.Wrapper):
    def __init__(self, env, shield):
        super().__init__(env)
        self.shield = shield
        self.last = {}

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._inputs = {k: info[k] for k in ENV_KEYS}
        self.shield.reset(self._inputs)
        return obs, info

    def step(self, action):
        proposed = {"pump": "true" if int(action) == 1 else "false"}
        out, sinfo = self.shield.step(self._inputs, proposed)
        safe_action = 1 if out["pump"] == "true" else 0
        obs, r, term, trunc, info = self.env.step(safe_action)
        self._inputs = {k: info[k] for k in ENV_KEYS}
        info.update(sinfo)
        info["override"] = bool(safe_action != int(action))
        info["proposed_action"] = int(action)
        info["safe_action"] = safe_action
        return obs, r, term, trunc, info


def shield_env(env, kind):
    from ch8.gr1_shield import StaticGR1Shield, AdaptiveGR1Shield, AdaptiveGR1ShieldV2
    if kind == "none":
        return env
    if kind == "gr1":
        return GR1ShieldWrapper(env, StaticGR1Shield(controller("spec_0")))
    if kind.startswith("gr1:"):
        return GR1ShieldWrapper(env, StaticGR1Shield(controller(kind.split(":", 1)[1])))
    if kind.startswith("adaptive:"):
        variant = kind.split(":", 1)[1]
        start = next(iter(ADAPT_VARIANTS[variant]))
        cls = AdaptiveGR1ShieldV2 if SEMANTICS == "v2" else AdaptiveGR1Shield
        return GR1ShieldWrapper(env, cls(controller(start), adaptations(variant), spec_id=start))
    if kind.startswith("oracle:"):
        return GR1ShieldWrapper(env, StaticGR1Shield(controller(kind.split(":", 1)[1])))
    return ShieldWrapper(env, {"static_1": Static_Shield_1, "static_2": Static_Shield_2,
                               "static_star": Static_Shield_Star}[kind]())
