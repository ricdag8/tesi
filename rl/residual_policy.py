from __future__ import annotations

import numpy as np


class ZeroResidualPolicy:
    """Debug policy that always returns zero residual joint offsets."""

    def __init__(self, action_dim: int):
        self.action_dim = int(action_dim)

    def __call__(self, obs) -> np.ndarray:
        del obs
        return np.zeros(self.action_dim, dtype=np.float32)


class RandomResidualPolicy:
    """Small bounded random residual policy for blend-path smoke tests."""

    def __init__(self, action_dim: int, bound: float = 0.01, seed: int = 0):
        self.action_dim = int(action_dim)
        self.bound = float(bound)
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs) -> np.ndarray:
        del obs
        return self.rng.uniform(
            low=-self.bound,
            high=self.bound,
            size=self.action_dim,
        ).astype(np.float32)
