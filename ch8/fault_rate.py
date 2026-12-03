import numpy as np

from ch8.gr1_shield import StaticGR1Shield
from ch8.minepump_common import MinePumpEnvV1, controller

episodes, faults, steps = 100, [], 0
env = MinePumpEnvV1(unexpected_violation=False)
sh = StaticGR1Shield(controller("spec_0"))
rng = np.random.default_rng(0)
for ep in range(episodes):
    _, info = env.reset(seed=20_000 + ep)
    inputs = {k: info[k] for k in ("highwater", "methane")}
    sh.reset(inputs)
    for t in range(2000):
        out, si = sh.step(inputs, {"pump": "true" if rng.integers(0, 2) else "false"})
        _, _, _, _, info = env.step(1 if out["pump"] == "true" else 0)
        steps += 1
        if si["deadlock"] or not (info["guarantee_1"] and info["guarantee_2"]):
            faults.append((ep, t, "deadlock" if si["deadlock"] else "guarantee"))
            break
        inputs = {k: info[k] for k in ("highwater", "methane")}
print("FAULT_RATE episodes", episodes, "steps", steps, "faulty_episodes", len(faults), faults[:10])
