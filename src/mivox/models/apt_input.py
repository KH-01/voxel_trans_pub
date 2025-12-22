# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class APTVocabSpec:
    pad_z: int = 120
    mask_z: int = 121
    empty_z: int = 0


class CrystalPositionalEmbedding(nn.Module):
    """
    Learned embedding for discrete 3D grid coordinates (nx, ny, nz).
    Sum of x/y/z embeddings. Coordinate vocab size: N+1 (includes PAD coord == N).
    """

    def __init__(self, grid_size: int, d_model: int) -> None:
        super().__init__()
        if grid_size <= 0:
            raise ValueError(f"grid_size must be positive. got {grid_size}")
        self.grid_size = int(grid_size)
        self.d_model = int(d_model)

        self.coord_vocab_size = self.grid_size + 1
        self.coord_pad_idx = self.grid_size  # PAD coordinate == N

        self.x_emb = nn.Embedding(self.coord_vocab_size, self.d_model, padding_idx=self.coord_pad_idx)
        self.y_emb = nn.Embedding(self.coord_vocab_size, self.d_model, padding_idx=self.coord_pad_idx)
        self.z_emb = nn.Embedding(self.coord_vocab_size, self.d_model, padding_idx=self.coord_pad_idx)

    def forward(self, nx: torch.Tensor, ny: torch.Tensor, nz: torch.Tensor) -> torch.Tensor:
        return self.x_emb(nx) + self.y_emb(ny) + self.z_emb(nz)


class CrystalInputLayer(nn.Module):
    """
    tokens: [B,N,4] (uint8/int32/int64) -> [B,N,d_model] float
    out = z_emb(Z) + pos_emb(nx,ny,nz)

    For speed:
      - If tokens already int32/int64, no conversion is done.
      - Recommended: preload tokens as int32 once.
    """

    def __init__(
        self,
        grid_size: int,
        d_model: int = 256,
        z_vocab_size: int = 256,
        vocab: Optional[APTVocabSpec] = None,
        strict: bool = False,  # set True if you want runtime range checks
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.d_model = int(d_model)
        self.z_vocab_size = int(z_vocab_size)
        self.vocab = vocab or APTVocabSpec()
        self.strict = bool(strict)

        if self.z_vocab_size < max(self.vocab.pad_z, self.vocab.mask_z) + 1:
            raise ValueError(
                f"z_vocab_size too small: {self.z_vocab_size}. "
                f"Need >= {max(self.vocab.pad_z, self.vocab.mask_z) + 1}"
            )

        self.z_emb = nn.Embedding(self.z_vocab_size, self.d_model, padding_idx=int(self.vocab.pad_z))
        self.pos_emb = CrystalPositionalEmbedding(grid_size=self.grid_size, d_model=self.d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.size(-1) != 4:
            raise ValueError(f"tokens must have shape [B,N,4]. got {tuple(tokens.shape)}")

        # Accept uint8 / int32 / int64. Prefer int32 for speed+memory.
        if tokens.dtype == torch.uint8:
            t = tokens.to(torch.int32)
        elif tokens.dtype in (torch.int32, torch.int64):
            t = tokens
        else:
            t = tokens.to(torch.int32)

        Z = t[..., 0]
        nx = t[..., 1]
        ny = t[..., 2]
        nz = t[..., 3]

        if self.strict:
            if torch.any(Z < 0) or torch.any(Z >= self.z_vocab_size):
                raise ValueError("Z out of range for z_vocab_size")
            if torch.any(nx < 0) or torch.any(nx > self.grid_size):
                raise ValueError("nx out of range (expected 0..N)")
            if torch.any(ny < 0) or torch.any(ny > self.grid_size):
                raise ValueError("ny out of range (expected 0..N)")
            if torch.any(nz < 0) or torch.any(nz > self.grid_size):
                raise ValueError("nz out of range (expected 0..N)")

        return self.z_emb(Z) + self.pos_emb(nx, ny, nz)

    def make_pad_mask(self, tokens: torch.Tensor) -> torch.Tensor:
        # True means ignore (PAD)
        Z = tokens[..., 0]
        if Z.dtype == torch.uint8:
            Z = Z.to(torch.int32)
        return Z.eq(int(self.vocab.pad_z))
