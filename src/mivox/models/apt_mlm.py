from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import inspect
import torch
import torch.nn as nn

from .apt_input import CrystalInputLayer


def _filter_kwargs_for_init(cls_or_fn, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Filter kwargs by __init__ signature (or callable signature).
    If it accepts **kwargs, return as-is.
    """
    sig = inspect.signature(cls_or_fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    allowed = set(params.keys())
    # if it's __init__, drop self
    allowed.discard("self")
    return {k: v for k, v in kwargs.items() if k in allowed}


class AptTransformerMLM(nn.Module):
    """
    Minimal Transformer Encoder for APT MLM (G1: ckpt compat + logits output).

    Input tokens: (B, T, 4) with [Z, nx, ny, nz]
    Output: logits for Z at each position: (B, T, z_vocab_size)

    This class is designed to be robust against minor naming differences in CrystalInputLayer:
    - It filters init kwargs by signature.
    - It tries multiple forward call patterns for the input layer.
    """

    def __init__(
        self,
        *,
        # APT grid / token spec
        grid_size: int = 29,
        nmax: int = 550,
        max_element_z: int = 118,
        pad_z: int = 120,
        mask_z: int = 121,
        empty_z: int = 0,
        coord_mask_value: int = 29,
        # Transformer
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        norm_first: bool = False,
        activation: str = "gelu",
    ) -> None:
        super().__init__()

        self.grid_size = grid_size
        self.nmax = nmax
        self.max_element_z = max_element_z
        self.pad_z = pad_z
        self.mask_z = mask_z
        self.empty_z = empty_z
        self.coord_mask_value = coord_mask_value

        # Z vocab includes special tokens as highest ids (pad/mask).
        self.z_vocab_size = max(max_element_z, pad_z, mask_z) + 1

        # ---- Build CrystalInputLayer robustly ----
        # Prepare a superset of possible parameter names used by CrystalInputLayer in different versions.
        cand = {
            # grid size
            "grid_size": grid_size,
            "N": grid_size,
            "coord_size": grid_size,
            "n_grid": grid_size,

            # embedding dim
            "d_model": d_model,
            "emb_dim": d_model,
            "dim": d_model,

            # Z range / vocab
            "max_element_z": max_element_z,
            "max_z": max_element_z,
            "max_atomic_number": max_element_z,
            "num_elements": max_element_z,
            "z_vocab_size": self.z_vocab_size,
            "vocab_size": self.z_vocab_size,
            "vocab_z": self.z_vocab_size,

            # special tokens
            "pad_z_token": pad_z,
            "pad_z": pad_z,
            "pad_id": pad_z,
            "pad_idx": pad_z,

            "mask_z_token": mask_z,
            "mask_z": mask_z,
            "mask_id": mask_z,
            "mask_idx": mask_z,

            "empty_z": empty_z,
        }

        # Filter by actual signature
        try:
            init_sig = inspect.signature(CrystalInputLayer.__init__)
            init_params = set(init_sig.parameters.keys())
            init_params.discard("self")
        except Exception:
            init_params = set()

        input_kwargs = {k: v for k, v in cand.items() if (not init_params) or (k in init_params)}
        # Extra safety: if signature is available, ensure we only pass allowed kwargs
        input_kwargs = _filter_kwargs_for_init(CrystalInputLayer.__init__, input_kwargs)

        self.input_layer = CrystalInputLayer(**input_kwargs)

        # ---- Transformer Encoder ----
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # ---- MLM head ----
        self.mlm_head = nn.Linear(d_model, self.z_vocab_size)

    def forward_logits(
        self,
        tokens: torch.Tensor,
        *,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        out = self.forward(tokens, src_key_padding_mask=src_key_padding_mask, **kwargs)
        if isinstance(out, dict) and torch.is_tensor(out.get("logits", None)):
            return out["logits"]
        if torch.is_tensor(out):
            return out
        raise TypeError("forward_logits: unexpected output type")

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        **_: Any,
    ) -> dict:
        """
        tokens: (B,T,4) LongTensor
        src_key_padding_mask: (B,T) bool, True indicates PAD positions.
        """
        if tokens.dim() != 3 or tokens.size(-1) != 4:
            raise ValueError(f"tokens must be (B,T,4), got {tuple(tokens.shape)}")

        z = tokens[:, :, 0].long()
        nx = tokens[:, :, 1].long()
        ny = tokens[:, :, 2].long()
        nz = tokens[:, :, 3].long()

        x = self._input_embed(tokens, z, nx, ny, nz)  # (B,T,d_model)
        h = self.encoder(x, src_key_padding_mask=src_key_padding_mask)  # (B,T,d_model)
        logits = self.mlm_head(h)  # (B,T,z_vocab_size)
        return {"logits": logits}

    def _input_embed(
        self,
        tokens: torch.Tensor,
        z: torch.Tensor,
        nx: torch.Tensor,
        ny: torch.Tensor,
        nz: torch.Tensor,
    ) -> torch.Tensor:
        """
        Try multiple CrystalInputLayer forward signatures:
        1) input_layer(z, nx, ny, nz)
        2) input_layer(tokens)
        3) input_layer(z, pos) where pos=(...,3)
        """
        # (1)
        try:
            return self.input_layer(z, nx, ny, nz)
        except TypeError:
            pass

        # (2)
        try:
            return self.input_layer(tokens)
        except TypeError:
            pass

        # (3)
        pos = torch.stack([nx, ny, nz], dim=-1)
        try:
            return self.input_layer(z, pos)
        except Exception as e:
            raise RuntimeError(
                "CrystalInputLayer forward signature mismatch. Tried:\n"
                "- input_layer(z,nx,ny,nz)\n"
                "- input_layer(tokens)\n"
                "- input_layer(z,pos)\n"
                f"Original error: {e}"
            ) from e
