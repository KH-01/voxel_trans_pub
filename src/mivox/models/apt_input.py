from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


class CrystalPositionalEmbedding(nn.Module):
    """
    Position embedding for (nx, ny, nz).

    Spec alignment:
      - grid_size = N = int(round(L/Box))
      - coordinate indices are in [0..N-1]
      - PAD/MASK coordinate index is N (i.e., grid_size)
      - therefore vocab_size = N + 1, padding_idx = N

    Implementation:
      - embed x/y/z separately
      - concat -> Linear -> (optional LN/GELU) -> d_model
    """

    def __init__(self, grid_size: int, d_model: int = 256, coord_embed_dim: int = 64) -> None:
        super().__init__()
        if grid_size <= 0:
            raise ValueError("grid_size must be > 0")

        self.grid_size = int(grid_size)
        self.padding_idx = int(grid_size)
        vocab_size = int(grid_size) + 1  # includes padding index N

        self.emb_x = nn.Embedding(vocab_size, coord_embed_dim, padding_idx=self.padding_idx)
        self.emb_y = nn.Embedding(vocab_size, coord_embed_dim, padding_idx=self.padding_idx)
        self.emb_z = nn.Embedding(vocab_size, coord_embed_dim, padding_idx=self.padding_idx)

        self.proj = nn.Sequential(
            nn.Linear(coord_embed_dim * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, nx: torch.Tensor, ny: torch.Tensor, nz: torch.Tensor) -> torch.Tensor:
        """
        nx,ny,nz: [B, S] long
        returns:  [B, S, d_model]
        """
        vx = self.emb_x(nx)
        vy = self.emb_y(ny)
        vz = self.emb_z(nz)
        v = torch.cat([vx, vy, vz], dim=-1)
        return self.proj(v)


class CrystalInputLayer(nn.Module):
    """
    Input layer for APT:
      token = (Z, nx, ny, nz) uint8
      -> z_embedding + positional_embedding
      -> [B, NMAX, d_model]

    Z embedding:
      - vocabulary includes [0..121] (Empty=0, elements up to 118, PAD=120, MASK=121)
      - padding_idx = PAD_Z (=120) so PAD embedding is stable and excluded from updates
    """

    def __init__(
        self,
        max_element_z: int = 118,
        grid_size: int = 29,
        d_model: int = 256,
        pad_z_token: int = 120,
        mask_z_token: int = 121,
        z_embed_dim: Optional[int] = None,
        coord_embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.max_element_z = int(max_element_z)
        self.grid_size = int(grid_size)
        self.d_model = int(d_model)
        self.pad_z_token = int(pad_z_token)
        self.mask_z_token = int(mask_z_token)

        # Ensure embedding table can index PAD/MASK tokens
        z_vocab_size = int(self.mask_z_token) + 1  # 0..121 => 122
        if self.pad_z_token >= z_vocab_size:
            raise ValueError("pad_z_token must be < z_vocab_size")
        if self.mask_z_token >= z_vocab_size:
            raise ValueError("mask_z_token must be < z_vocab_size")

        z_dim = int(z_embed_dim) if z_embed_dim is not None else int(d_model)
        self.z_emb = nn.Embedding(z_vocab_size, z_dim, padding_idx=self.pad_z_token)

        self.pos_emb = CrystalPositionalEmbedding(grid_size=self.grid_size, d_model=d_model, coord_embed_dim=coord_embed_dim)

        # If z_dim != d_model, project
        self.z_proj = nn.Identity() if z_dim == d_model else nn.Linear(z_dim, d_model)

    def forward(
        self,
        z: torch.Tensor,
        nx: Optional[torch.Tensor] = None,
        ny: Optional[torch.Tensor] = None,
        nz: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Accepts either:
          - tokens: [B, S, 4] uint8/long in `z` and nx=ny=nz=None
        OR
          - z,nx,ny,nz: [B, S] uint8/long each

        Returns:
          x: [B, S, d_model]
        """
        if nx is None and ny is None and nz is None:
            # tokens mode
            if z.ndim != 3 or z.size(-1) != 4:
                raise ValueError("If nx/ny/nz are None, `z` must be tokens with shape [B,S,4].")
            tokens = z
            z = tokens[..., 0]
            nx = tokens[..., 1]
            ny = tokens[..., 2]
            nz = tokens[..., 3]

        assert nx is not None and ny is not None and nz is not None

        # uint8 -> long for Embedding
        z_i = z.long()
        nx_i = nx.long()
        ny_i = ny.long()
        nz_i = nz.long()

        z_vec = self.z_proj(self.z_emb(z_i))
        p_vec = self.pos_emb(nx_i, ny_i, nz_i)
        return z_vec + p_vec
