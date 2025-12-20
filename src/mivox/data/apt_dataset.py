from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from torch.utils.data import Dataset


class APTSequenceDataset(Dataset):
    """
    Dataset for APT token sequences saved as a single large array.

    Expected file:
      - .npy with shape [num_samples, NMAX, 4], dtype=uint8
    Returns:
      - torch.Tensor uint8 with shape [NMAX,4]
    """

    def __init__(self, npy_path: Union[str, Path], mmap: bool = True) -> None:
        self.npy_path = Path(npy_path)
        if not self.npy_path.exists():
            raise FileNotFoundError(f"APTSequenceDataset file not found: {self.npy_path}")

        self._arr = np.load(str(self.npy_path), mmap_mode="r" if mmap else None)
        if self._arr.ndim != 3 or self._arr.shape[-1] != 4:
            raise ValueError(f"Invalid APT array shape: {self._arr.shape} (expected [S,NMAX,4])")
        if self._arr.dtype != np.uint8:
            raise ValueError(f"Invalid APT dtype: {self._arr.dtype} (expected uint8)")

    def __len__(self) -> int:
        return int(self._arr.shape[0])

    @property
    def nmax(self) -> int:
        return int(self._arr.shape[1])

    def __getitem__(self, idx: int) -> torch.Tensor:
        x = np.asarray(self._arr[idx])  # ensure ndarray view
        return torch.from_numpy(x)  # uint8 [NMAX,4]
