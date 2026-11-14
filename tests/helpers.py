"""Test helpers shared across modules (fixtures live in conftest.py)."""

from __future__ import annotations

import numpy as np


def random_rgba(rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    return rng.integers(0, 256, size=(height, width, 4), dtype=np.uint8)
