# src/mivox/generation/seed.py
from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np

try:
    import torch
except Exception as e:
    torch = None  # type: ignore


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """
    Seed all relevant RNGs for reproducibility:
      - Python random
      - NumPy
      - PyTorch CPU
      - PyTorch CUDA (all devices)

    If deterministic=True:
      - Force deterministic algorithms when possible (may reduce performance)
      - Disable cuDNN benchmark
      - Set CUBLAS workspace config for determinism (CUDA>=10.2)

    Notes:
      - Full bitwise reproducibility on GPU can still be affected by:
        TF32, non-deterministic ops, driver/CUDA version differences, etc.
      - Ensure model.eval() during generation (dropout off).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    if torch is None:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # cuDNN / CUDA deterministic settings
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            # older torch or unsupported setting
            pass

        try:
            torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
            torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]
        except Exception:
            pass

        # For matmul determinism (and to avoid silent TF32 behavior changes)
        try:
            torch.backends.cuda.matmul.allow_tf32 = False  # type: ignore[attr-defined]
        except Exception:
            pass
        try:
            torch.backends.cudnn.allow_tf32 = False  # type: ignore[attr-defined]
        except Exception:
            pass


def make_torch_generator(seed: int, device: Optional[str] = None):
    """
    Optional helper for deterministic sampling:
      g = make_torch_generator(seed, device="cuda")
      idx = torch.multinomial(probs, 1, generator=g)
    """
    if torch is None:
        return None
    g = torch.Generator(device=device) if device is not None else torch.Generator()
    g.manual_seed(seed)
    return g
