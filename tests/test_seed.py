# tests/test_seed.py
from __future__ import annotations

import random

import numpy as np

from mivox.generation.seed import seed_everything


def test_seed_everything_python_numpy_repeatable():
    seed_everything(123, deterministic=False)
    a1 = random.random()
    b1 = np.random.rand()

    seed_everything(123, deterministic=False)
    a2 = random.random()
    b2 = np.random.rand()

    assert a1 == a2
    assert b1 == b2
