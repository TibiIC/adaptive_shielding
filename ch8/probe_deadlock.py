import sys

import numpy as np

from ch8.gr1_shield import StaticGR1Shield
from ch8.minepump_common import MinePumpEnvV1, R_WEAK, controller

spec, v2 = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "v2"
first = []
for seed in range(3):
    env = MinePumpEnvV1(unexpected_violation=True, R=R_WEAK if v2 else 6.0)
    _, info = env.reset(seed=500 + seed)
    sh = StaticGR1Shield(controller(spec))
    inputs = {k: info[k] for k in ("highwater", "methane")}
    sh.reset(inputs)
    rng = np.random.default_rng(seed)
    step = None
    for t in range(6000):
        out, si = sh.step(inputs, {"pump": "true" if rng.integers(0, 2) else "false"})
        if si["deadlock"]:
            step = t
            break
        _, _, _, _, info = env.step(1 if out["pump"] == "true" else 0)
        inputs = {k: info[k] for k in ("highwater", "methane")}
    first.append(step)
print("FIRST_DEADLOCK", spec, first)
