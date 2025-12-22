# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class APTArrayMeta:
    num_samples: int
    nmax: int
    token_dim: int
    dtype: str


class APTSequenceDataset(Dataset):
    """
    Loads APT token sequences saved as .npy:
      shape: [S, NMAX, 4], dtype: uint8

    If mmap=True, np.load uses memmap read-only.
    We copy each sample to a writable array to avoid undefined behavior warnings.
    """

    def __init__(self, npy_path: str | Path, mmap: bool = True) -> None:
        self.npy_path = str(Path(npy_path))
        self.mmap = bool(mmap)

        self._arr: Optional[np.ndarray] = None
        self._meta: APTArrayMeta = self._read_meta()

    def _read_meta(self) -> APTArrayMeta:
        path = Path(self.npy_path)
        if not path.exists():
            raise FileNotFoundError(f"APT .npy not found: {path}")

        mm = np.load(self.npy_path, mmap_mode="r" if self.mmap else None)
        if mm.ndim != 3 or mm.shape[2] != 4:
            raise ValueError(f"APT array must have shape [S,NMAX,4]. Got: {mm.shape}")
        if mm.dtype != np.uint8:
            raise ValueError(f"APT array dtype must be uint8. Got: {mm.dtype}")

        return APTArrayMeta(
            num_samples=int(mm.shape[0]),
            nmax=int(mm.shape[1]),
            token_dim=int(mm.shape[2]),
            dtype=str(mm.dtype),
        )

    def _ensure_open(self) -> None:
        if self._arr is None:
            self._arr = np.load(self.npy_path, mmap_mode="r" if self.mmap else None)

    def __len__(self) -> int:
        return self._meta.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        self._ensure_open()
        assert self._arr is not None

        x = self._arr[idx]  # [NMAX,4] uint8 (may be read-only view)
        x = np.array(x, copy=True)  # force writable + contiguous
        return torch.from_numpy(x)  # uint8

    @property
    def meta(self) -> APTArrayMeta:
        return self._meta

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_arr"] = None
        return d
