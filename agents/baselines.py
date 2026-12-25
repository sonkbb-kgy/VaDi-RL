from __future__ import annotations

from typing import Optional

import numpy as np

from env import MultiUAVMECEnv
from .nearest_greedy import choose_nearest_greedy_action

BASELINE_METHODS = ("random", "nearest_greedy")


def choose_baseline_action(
    env: MultiUAVMECEnv,
    observation: np.ndarray,
    method: str,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if method == "random":
        return env.sample_random_action(rng=rng)
    if method == "nearest_greedy":
        return choose_nearest_greedy_action(env)
    raise ValueError(f"Unknown baseline method: {method!r}")
