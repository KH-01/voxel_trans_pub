#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
APT MLM pretraining (experiment-ready)
- Step B: evaluation breakdown
- E-2: coord masking option (input-side)
- E-4: coord prediction (multi-head, multi-task)

Features:
- runs/apt_mlm/<exp_name>/{config.json, metrics.jsonl, last.ckpt, best.ckpt}
- resume support
- preload-device {none,cpu,gpu} (no repeated transfers when cpu/gpu)
- AMP compatibility wrapper (torch.amp / torch.cuda.amp)
- masked accuracy breakdown:
  * Z: total / real(Z>0) / empty(Z==0) / seenZ / unseenZ
  * Coords (if mask_coords): total + per-axis
- best.ckpt updated also at final eval

Token format: (Z, nx, ny, nz) with dtype uint8
Special tokens (from manifest):
  PAD: (PAD_Z, N, N, N)
  MASK: (MASK_Z, N, N, N)
Coord mask value: N (from manifest["spec"]["N"])
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# sys.path: make "src/" visible when running "python scripts/..."
# -------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# -------------------------
# basic helpers
# -------------------------
def now_compact() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, obj: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, obj: Dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def seed_all(seed: int) -> None:
    # prefer project helper if available
    try:
        from src.mivox.utils.seed import seed_all as _seed_all  # type: ignore
        _seed_all(int(seed))
        return
    except Exception:
        pass

    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(s: str) -> torch.device:
    s = str(s).lower().strip()
    if s in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if s == "cpu":
        return torch.device("cpu")
    if s.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device(s)
    return torch.device(s)


def to_device_once(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return t.to(device=device, non_blocking=True)


# -------------------------
# AMP compatibility wrapper
# -------------------------
def torch_amp_objects(device: torch.device, enabled: bool):
    """
    Returns:
      autocast_ctx(enabled_flag: bool) -> context manager
      scaler: GradScaler
    Compatible with:
      - torch.amp.autocast(device_type=..., enabled=...)
      - torch.cuda.amp.autocast(enabled=...)
    """
    enabled = bool(enabled and device.type == "cuda")

    try:
        from torch.amp import autocast as _autocast  # type: ignore[attr-defined]
        from torch.amp import GradScaler as _GradScaler  # type: ignore[attr-defined]

        def autocast_ctx(enabled_flag: bool):
            return _autocast(device_type=device.type, enabled=bool(enabled_flag))

        # GradScaler signature differs across versions
        try:
            scaler = _GradScaler(device_type=device.type, enabled=enabled)
        except TypeError:
            scaler = _GradScaler(device.type, enabled=enabled)

        return autocast_ctx, scaler
    except Exception:
        pass

    from torch.cuda.amp import autocast as _autocast  # type: ignore
    from torch.cuda.amp import GradScaler as _GradScaler  # type: ignore

    def autocast_ctx(enabled_flag: bool):
        return _autocast(enabled=bool(enabled_flag))

    scaler = _GradScaler(enabled=enabled)
    return autocast_ctx, scaler


# -------------------------
# Model blocks
# -------------------------
@dataclass
class APTModelSpec:
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 6
    dim_feedforward: int = 1024
    dropout: float = 0.1
    norm_first: bool = True

    z_vocab: int = 122
    pad_z: int = 120
    mask_z: int = 121


class CrystalPositionalEmbedding(nn.Module):
    """Sum of three coordinate embeddings (nx, ny, nz), each in [0..N]."""

    def __init__(self, N: int, d_model: int):
        super().__init__()
        self.N = int(N)
        self.d_model = int(d_model)
        self.ex = nn.Embedding(self.N + 1, d_model)
        self.ey = nn.Embedding(self.N + 1, d_model)
        self.ez = nn.Embedding(self.N + 1, d_model)

    def forward(self, nx: torch.Tensor, ny: torch.Tensor, nz: torch.Tensor) -> torch.Tensor:
        return self.ex(nx) + self.ey(ny) + self.ez(nz)


class CrystalInputLayer(nn.Module):
    """tokens -> z_emb + pos_emb -> [B,N,d_model]"""

    def __init__(self, N: int, spec: APTModelSpec):
        super().__init__()
        self.N = int(N)
        self.spec = spec
        self.z_emb = nn.Embedding(spec.z_vocab, spec.d_model, padding_idx=spec.pad_z)
        self.pos_emb = CrystalPositionalEmbedding(N=self.N, d_model=spec.d_model)
        self.dropout = nn.Dropout(spec.dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tok = tokens.long() if tokens.dtype != torch.long else tokens

        # NOTE: coords may contain N as "coord mask" token; clamp keeps them in-range for embeddings.
        z = tok[..., 0].clamp_min(0)
        nx = tok[..., 1].clamp_min(0).clamp_max(self.N)
        ny = tok[..., 2].clamp_min(0).clamp_max(self.N)
        nz = tok[..., 3].clamp_min(0).clamp_max(self.N)

        x = self.z_emb(z) + self.pos_emb(nx, ny, nz)
        return self.dropout(x)


class APTEncoderForMLM(nn.Module):
    """
    Multi-head model:
      - Z head: vocab = z_vocab
      - Coord heads: vocab = N+1
    """

    def __init__(self, N: int, model_spec: APTModelSpec):
        super().__init__()
        self.N = int(N)
        self.model_spec = model_spec

        self.input_layer = CrystalInputLayer(N=self.N, spec=model_spec)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_spec.d_model,
            nhead=model_spec.nhead,
            dim_feedforward=model_spec.dim_feedforward,
            dropout=model_spec.dropout,
            batch_first=True,
            norm_first=model_spec.norm_first,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=model_spec.num_layers)

        self.z_head = nn.Linear(model_spec.d_model, model_spec.z_vocab)
        coord_vocab = self.N + 1
        self.cx_head = nn.Linear(model_spec.d_model, coord_vocab)
        self.cy_head = nn.Linear(model_spec.d_model, coord_vocab)
        self.cz_head = nn.Linear(model_spec.d_model, coord_vocab)

    def forward(self, tokens: torch.Tensor, key_padding_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.input_layer(tokens)  # [B,N,d]
        h = self.encoder(x, src_key_padding_mask=key_padding_mask)  # [B,N,d]
        return {
            "logits_z": self.z_head(h),   # [B,N,Vz]
            "logits_cx": self.cx_head(h), # [B,N,N+1]
            "logits_cy": self.cy_head(h),
            "logits_cz": self.cz_head(h),
        }


# -------------------------
# Data loading
# -------------------------
def load_manifest(data_dir: Path) -> Dict:
    path = data_dir / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"manifest.json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split_npy(data_dir: Path, split: str) -> np.ndarray:
    path = data_dir / f"{split}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{split}.npy not found: {path}")
    return np.load(str(path), mmap_mode="r")


def np_to_torch_u8(x: np.ndarray, copy: bool) -> torch.Tensor:
    # copy=True avoids "numpy array is not writable" warnings and makes behavior well-defined
    if copy:
        x = np.array(x, copy=True)
    return torch.from_numpy(x)  # uint8


# -------------------------
# MLM helpers
# -------------------------
def build_pad_mask(tokens: torch.Tensor, pad_z: int) -> torch.Tensor:
    return (tokens[..., 0] == int(pad_z))  # True=PAD(ignore)


def build_mlm_candidates(tokens: torch.Tensor, pad_mask: torch.Tensor, mask_mode: str) -> torch.Tensor:
    """
    mask_mode:
      - "all": any non-PAD token is candidate
      - "real": only Z!=0 and non-PAD are candidate (exclude Empty)
    """
    cand = ~pad_mask
    if mask_mode == "real":
        cand = cand & (tokens[..., 0] != 0)
    return cand


def mlm_mask_z_and_coords(
    tokens: torch.Tensor,
    pad_mask: torch.Tensor,
    mask_z: int,
    mask_prob: float,
    rng: Optional[torch.Generator],
    mask_mode: str,
    mask_coords: bool,
    coord_mask_value: int,
    coord_mask_strategy: str,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Build masked inputs and labels.

    Returns:
      tokens_in: [B,N,4]
      labels_z : [B,N] with -100 ignore
      labels_cx, labels_cy, labels_cz: [B,N] with -100 ignore (or None if mask_coords=False)

    Masking policy:
      - sample mask_pos from candidates with prob=mask_prob
      - Z at mask_pos is replaced with MASK_Z; labels_z at mask_pos is original Z
      - if mask_coords:
          coord_mask_strategy:
            - "one_axis": for each masked token, randomly choose one axis (x/y/z) to mask to coord_mask_value (=N)
            - "all_axes": mask x,y,z all to coord_mask_value
        labels for masked coord axes are original coords (0..N-1); others are -100.
    """
    device = tokens.device
    B, N, _ = tokens.shape

    candidates = build_mlm_candidates(tokens, pad_mask, mask_mode=mask_mode)
    r = torch.rand((B, N), device=device, generator=rng)
    mask_pos = candidates & (r < float(mask_prob))

    # Z labels
    labels_z = torch.full((B, N), -100, dtype=torch.long, device=device)
    z = tokens[..., 0].long()
    labels_z[mask_pos] = z[mask_pos]

    tokens_in = tokens.clone()
    # set Z to mask token on masked positions
    if tokens_in.dtype == torch.uint8:
        tokens_in[..., 0][mask_pos] = torch.tensor(int(mask_z), dtype=torch.uint8, device=device)
    else:
        tokens_in[..., 0][mask_pos] = int(mask_z)

    # Coord labels + coord masking (optional)
    if not mask_coords:
        return tokens_in, labels_z, None, None, None

    # original coords
    cx0 = tokens[..., 1].long()
    cy0 = tokens[..., 2].long()
    cz0 = tokens[..., 3].long()

    labels_cx = torch.full((B, N), -100, dtype=torch.long, device=device)
    labels_cy = torch.full((B, N), -100, dtype=torch.long, device=device)
    labels_cz = torch.full((B, N), -100, dtype=torch.long, device=device)

    if coord_mask_strategy == "all_axes":
        labels_cx[mask_pos] = cx0[mask_pos]
        labels_cy[mask_pos] = cy0[mask_pos]
        labels_cz[mask_pos] = cz0[mask_pos]

        # set coords to coord_mask_value
        cmv = int(coord_mask_value)
        if tokens_in.dtype == torch.uint8:
            v = torch.tensor(cmv, dtype=torch.uint8, device=device)
            tokens_in[..., 1][mask_pos] = v
            tokens_in[..., 2][mask_pos] = v
            tokens_in[..., 3][mask_pos] = v
        else:
            tokens_in[..., 1][mask_pos] = cmv
            tokens_in[..., 2][mask_pos] = cmv
            tokens_in[..., 3][mask_pos] = cmv

    elif coord_mask_strategy == "one_axis":
        # axis choice per token (0=x,1=y,2=z) for masked positions
        axis = torch.randint(0, 3, (B, N), device=device, generator=rng)
        mx = mask_pos & (axis == 0)
        my = mask_pos & (axis == 1)
        mz = mask_pos & (axis == 2)

        labels_cx[mx] = cx0[mx]
        labels_cy[my] = cy0[my]
        labels_cz[mz] = cz0[mz]

        cmv = int(coord_mask_value)
        if tokens_in.dtype == torch.uint8:
            v = torch.tensor(cmv, dtype=torch.uint8, device=device)
            tokens_in[..., 1][mx] = v
            tokens_in[..., 2][my] = v
            tokens_in[..., 3][mz] = v
        else:
            tokens_in[..., 1][mx] = cmv
            tokens_in[..., 2][my] = cmv
            tokens_in[..., 3][mz] = cmv

    else:
        raise ValueError(f"Unknown coord_mask_strategy: {coord_mask_strategy}")

    return tokens_in, labels_z, labels_cx, labels_cy, labels_cz


@torch.no_grad()
def masked_metrics_z(
    logits_z: torch.Tensor,
    labels_z: torch.Tensor,
    seen_z_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    pred = logits_z.argmax(dim=-1)
    m = (labels_z != -100)

    n_mask = int(m.sum().item())
    if n_mask == 0:
        return {
            "masked_acc": 0.0,
            "masked_acc_real": 0.0,
            "masked_acc_empty": 0.0,
            "masked_acc_seenZ": 0.0,
            "masked_acc_unseenZ": 0.0,
            "n_mask": 0.0,
            "n_mask_real": 0.0,
            "n_mask_empty": 0.0,
            "n_mask_seenZ": 0.0,
            "n_mask_unseenZ": 0.0,
        }

    correct = (pred == labels_z)

    def acc(mask: torch.Tensor) -> float:
        k = int(mask.sum().item())
        if k == 0:
            return 0.0
        return float(correct[mask].float().mean().item())

    empty_m = m & (labels_z == 0)
    real_m = m & (labels_z > 0)

    if seen_z_mask is not None:
        lbl = labels_z.clone()
        lbl[~m] = 0
        lbl = lbl.clamp_min(0).clamp_max(seen_z_mask.numel() - 1)
        seen_m = m & seen_z_mask[lbl]
        unseen_m = m & (~seen_z_mask[lbl])
    else:
        seen_m = m & torch.zeros_like(m)
        unseen_m = m & torch.zeros_like(m)

    return {
        "masked_acc": acc(m),
        "masked_acc_real": acc(real_m),
        "masked_acc_empty": acc(empty_m),
        "masked_acc_seenZ": acc(seen_m),
        "masked_acc_unseenZ": acc(unseen_m),
        "n_mask": float(n_mask),
        "n_mask_real": float(int(real_m.sum().item())),
        "n_mask_empty": float(int(empty_m.sum().item())),
        "n_mask_seenZ": float(int(seen_m.sum().item())),
        "n_mask_unseenZ": float(int(unseen_m.sum().item())),
    }


@torch.no_grad()
def masked_metrics_coords(
    logits_cx: torch.Tensor,
    logits_cy: torch.Tensor,
    logits_cz: torch.Tensor,
    labels_cx: torch.Tensor,
    labels_cy: torch.Tensor,
    labels_cz: torch.Tensor,
) -> Dict[str, float]:
    """
    Coord masked accuracy:
      - coord_acc_total: aggregated over all labeled coord positions across axes
      - coord_acc_x/y/z: per-axis accuracy
      - coord_n_total, coord_n_x/y/z: label counts
    """
    def axis_stats(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, float]:
        m = (labels != -100)
        n = int(m.sum().item())
        if n == 0:
            return 0.0, 0.0
        pred = logits.argmax(dim=-1)
        acc = float((pred[m] == labels[m]).float().mean().item())
        return acc, float(n)

    acc_x, n_x = axis_stats(logits_cx, labels_cx)
    acc_y, n_y = axis_stats(logits_cy, labels_cy)
    acc_z, n_z = axis_stats(logits_cz, labels_cz)

    # total aggregated (by counts)
    total_n = n_x + n_y + n_z
    if total_n == 0:
        total_acc = 0.0
    else:
        # compute correct counts precisely
        def correct_count(logits: torch.Tensor, labels: torch.Tensor) -> float:
            m = (labels != -100)
            if int(m.sum().item()) == 0:
                return 0.0
            pred = logits.argmax(dim=-1)
            return float((pred[m] == labels[m]).sum().item())

        total_correct = correct_count(logits_cx, labels_cx) + correct_count(logits_cy, labels_cy) + correct_count(logits_cz, labels_cz)
        total_acc = float(total_correct / total_n)

    return {
        "coord_acc": float(total_acc),
        "coord_acc_x": float(acc_x),
        "coord_acc_y": float(acc_y),
        "coord_acc_z": float(acc_z),
        "coord_n": float(total_n),
        "coord_n_x": float(n_x),
        "coord_n_y": float(n_y),
        "coord_n_z": float(n_z),
    }


def compute_seen_z_mask(train_tokens: torch.Tensor, pad_z: int, z_vocab: int, device: torch.device) -> torch.Tensor:
    z = train_tokens[..., 0].reshape(-1).long()
    z = z[z != int(pad_z)]
    uniq = torch.unique(z)
    seen = torch.zeros((int(z_vocab),), dtype=torch.bool, device=device)
    uniq = uniq[(uniq >= 0) & (uniq < int(z_vocab))]
    seen[uniq] = True
    return seen


# -------------------------
# Checkpointing
# -------------------------
def save_checkpoint(path: Path, state: Dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> Dict:
    return torch.load(str(path), map_location="cpu")


def resolve_resume_path(resume: str) -> Path:
    p = Path(resume)
    if p.is_dir():
        ck = p / "last.ckpt"
        if not ck.exists():
            raise FileNotFoundError(f"resume dir has no last.ckpt: {ck}")
        return ck
    if not p.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {p}")
    return p


# -------------------------
# Eval
# -------------------------
@torch.no_grad()
def run_eval(
    model: nn.Module,
    val_tokens: torch.Tensor,
    pad_z: int,
    mask_z: int,
    mask_prob: float,
    mask_mode: str,
    mask_coords: bool,
    coord_mask_value: int,
    coord_mask_strategy: str,
    coord_loss_weight: float,
    batch_size: int,
    device: torch.device,
    amp_autocast,
    amp_enabled: bool,
    rng: Optional[torch.Generator],
    seen_z_mask: Optional[torch.Tensor],
) -> Dict[str, float]:
    model.eval()
    n = int(val_tokens.shape[0])

    losses_total = []
    losses_z = []
    losses_coord = []

    mets_z = []
    mets_c = []

    for i in range(0, n, batch_size):
        batch = val_tokens[i: i + batch_size]
        if batch.device != device:
            batch = to_device_once(batch, device)

        pad_mask = build_pad_mask(batch, pad_z=pad_z)
        tokens_in, labels_z, labels_cx, labels_cy, labels_cz = mlm_mask_z_and_coords(
            tokens=batch,
            pad_mask=pad_mask,
            mask_z=mask_z,
            mask_prob=mask_prob,
            rng=rng,
            mask_mode=mask_mode,
            mask_coords=mask_coords,
            coord_mask_value=coord_mask_value,
            coord_mask_strategy=coord_mask_strategy,
        )

        with amp_autocast(bool(amp_enabled and device.type == "cuda")):
            out = model(tokens_in, key_padding_mask=pad_mask)
            logits_z = out["logits_z"]

            loss_z = F.cross_entropy(
                logits_z.reshape(-1, logits_z.shape[-1]),
                labels_z.reshape(-1),
                ignore_index=-100,
            )

            loss_coord = torch.tensor(0.0, device=device)
            if mask_coords and (labels_cx is not None):
                # compute coord loss on labeled positions only (ignore_index=-100)
                coord_losses = []
                # x
                if int((labels_cx != -100).sum().item()) > 0:
                    coord_losses.append(
                        F.cross_entropy(out["logits_cx"].reshape(-1, out["logits_cx"].shape[-1]), labels_cx.reshape(-1), ignore_index=-100)
                    )
                # y
                if int((labels_cy != -100).sum().item()) > 0:
                    coord_losses.append(
                        F.cross_entropy(out["logits_cy"].reshape(-1, out["logits_cy"].shape[-1]), labels_cy.reshape(-1), ignore_index=-100)
                    )
                # z
                if int((labels_cz != -100).sum().item()) > 0:
                    coord_losses.append(
                        F.cross_entropy(out["logits_cz"].reshape(-1, out["logits_cz"].shape[-1]), labels_cz.reshape(-1), ignore_index=-100)
                    )

                if len(coord_losses) > 0:
                    loss_coord = torch.stack(coord_losses).mean()

            loss_total = loss_z + float(coord_loss_weight) * loss_coord

        losses_total.append(float(loss_total.item()))
        losses_z.append(float(loss_z.item()))
        losses_coord.append(float(loss_coord.item()))

        mz = masked_metrics_z(logits_z, labels_z, seen_z_mask=seen_z_mask)
        mets_z.append(mz)

        if mask_coords and (labels_cx is not None):
            mc = masked_metrics_coords(
                out["logits_cx"], out["logits_cy"], out["logits_cz"],
                labels_cx, labels_cy, labels_cz
            )
        else:
            mc = {
                "coord_acc": 0.0, "coord_acc_x": 0.0, "coord_acc_y": 0.0, "coord_acc_z": 0.0,
                "coord_n": 0.0, "coord_n_x": 0.0, "coord_n_y": 0.0, "coord_n_z": 0.0,
            }
        mets_c.append(mc)

    def mean(xs):
        return float(np.mean(xs)) if xs else 0.0

    out = {
        "val_loss": mean(losses_total),
        "val_loss_z": mean(losses_z),
        "val_loss_coord": mean(losses_coord),

        "val_masked_acc": mean([m["masked_acc"] for m in mets_z]),
        "val_masked_acc_real": mean([m["masked_acc_real"] for m in mets_z]),
        "val_masked_acc_empty": mean([m["masked_acc_empty"] for m in mets_z]),
        "val_masked_acc_seenZ": mean([m["masked_acc_seenZ"] for m in mets_z]),
        "val_masked_acc_unseenZ": mean([m["masked_acc_unseenZ"] for m in mets_z]),

        "val_coord_acc": mean([m["coord_acc"] for m in mets_c]),
        "val_coord_acc_x": mean([m["coord_acc_x"] for m in mets_c]),
        "val_coord_acc_y": mean([m["coord_acc_y"] for m in mets_c]),
        "val_coord_acc_z": mean([m["coord_acc_z"] for m in mets_c]),
        "val_coord_n": mean([m["coord_n"] for m in mets_c]),
        "val_coord_n_x": mean([m["coord_n_x"] for m in mets_c]),
        "val_coord_n_y": mean([m["coord_n_y"] for m in mets_c]),
        "val_coord_n_z": mean([m["coord_n_z"] for m in mets_c]),
    }

    model.train()
    return out


# -------------------------
# main
# -------------------------
def main() -> None:
    p = argparse.ArgumentParser()

    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="runs/apt_mlm")
    p.add_argument("--exp-name", type=str, default="", help="default: timestamp")

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--preload-device", choices=["none", "cpu", "gpu"], default="gpu")
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--tf32", action="store_true")

    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--resume", type=str, default="", help="ckpt path or exp dir")

    p.add_argument("--mask-prob", type=float, default=0.15)
    p.add_argument(
        "--mask-mode",
        choices=["all", "real"],
        default="real",
        help="MLM masking candidates. all: mask any non-PAD token. real: mask only Z!=0 (exclude Empty).",
    )

    # E-2/E-4 controls
    p.add_argument("--mask-coords", action="store_true", help="also mask coords at masked token positions")
    p.add_argument(
        "--coord-mask-strategy",
        choices=["one_axis", "all_axes"],
        default="one_axis",
        help="coord masking strategy when --mask-coords is enabled",
    )
    p.add_argument(
        "--coord-loss-weight",
        type=float,
        default=1.0,
        help="loss_total = loss_z + coord_loss_weight * loss_coord (coord loss is mean over active axes)",
    )

    p.add_argument("--overfit-n", type=int, default=0)
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--max-val-samples", type=int, default=0)

    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--dim-feedforward", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--norm-first", action="store_true")

    p.add_argument("--seed", type=int, default=0)

    args = p.parse_args()

    exp_name = args.exp_name.strip() or now_compact()
    base_out = Path(args.out_dir)

    # keep default behavior: runs/apt_mlm/<exp_name>/
    if base_out.name == "apt_mlm":
        exp_dir = base_out / exp_name
    else:
        exp_dir = base_out / "apt_mlm" / exp_name
    mkdir(exp_dir)

    save_json(exp_dir / "config.json", vars(args))

    device = resolve_device(args.device)
    seed_all(args.seed)

    if device.type == "cuda" and args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir)
    manifest = load_manifest(data_dir)

    N = int(manifest["spec"]["N"])
    NMAX = int(manifest["spec"]["nmax"])
    PAD_Z = int(manifest["spec"]["special_tokens"]["PAD"][0])
    MASK_Z = int(manifest["spec"]["special_tokens"]["MASK"][0])
    coord_mask_value = int(N)  # E-2/E-4: use manifest N as coord mask token

    print("=== APT MLM (experiment-ready, Step B metrics + E-4 coord prediction) ===")
    print(f"exp_dir={exp_dir}")
    print(f"device={device.type}  preload_device={args.preload_device}  N={N}  NMAX={NMAX}")
    print(
        f"PAD_Z={PAD_Z} MASK_Z={MASK_Z} mask_prob={args.mask_prob} mask_mode={args.mask_mode} "
        f"mask_coords={bool(args.mask_coords)} coord_mask_value={coord_mask_value} coord_mask_strategy={args.coord_mask_strategy} "
        f"coord_loss_weight={args.coord_loss_weight}"
    )

    train_np = load_split_npy(data_dir, "train")
    val_np = load_split_npy(data_dir, "val")

    if args.max_train_samples and args.max_train_samples > 0:
        train_np = train_np[: int(args.max_train_samples)]
    if args.max_val_samples and args.max_val_samples > 0:
        val_np = val_np[: int(args.max_val_samples)]

    if args.overfit_n and args.overfit_n > 0:
        n = int(args.overfit_n)
        train_np = train_np[:n]
        val_np = val_np[:n]

    # copy_for_torch avoids non-writable memmap warning and is generally safer
    copy_for_torch = args.preload_device in ("cpu", "gpu")
    train_all = np_to_torch_u8(train_np, copy=copy_for_torch)
    val_all = np_to_torch_u8(val_np, copy=copy_for_torch)

    if args.preload_device == "cpu":
        if args.pin_memory:
            train_all = train_all.pin_memory()
            val_all = val_all.pin_memory()
    elif args.preload_device == "gpu":
        if device.type != "cuda":
            raise RuntimeError("--preload-device gpu requires --device cuda")
        train_all = to_device_once(train_all, device)
        val_all = to_device_once(val_all, device)

    print(f"train_all: {tuple(train_all.shape)} dtype={train_all.dtype} device={train_all.device}")
    print(f"val_all  : {tuple(val_all.shape)} dtype={val_all.dtype} device={val_all.device}")

    model_spec = APTModelSpec(
        d_model=int(args.d_model),
        nhead=int(args.nhead),
        num_layers=int(args.num_layers),
        dim_feedforward=int(args.dim_feedforward),
        dropout=float(args.dropout),
        norm_first=bool(args.norm_first),
        z_vocab=122,
        pad_z=PAD_Z,
        mask_z=MASK_Z,
    )

    model = APTEncoderForMLM(N=N, model_spec=model_spec).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    amp_autocast, scaler = torch_amp_objects(device, enabled=bool(args.amp))

    step = 0
    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume.strip():
        ckpt_path = resolve_resume_path(args.resume.strip())
        ck = load_checkpoint(ckpt_path)
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        if ck.get("scaler") is not None and hasattr(scaler, "load_state_dict"):
            try:
                scaler.load_state_dict(ck["scaler"])
            except Exception:
                pass
        step = int(ck.get("step", 0))
        start_epoch = int(ck.get("epoch", 0))
        best_val_loss = float(ck.get("best_val_loss", float("inf")))
        print(f"[resume] loaded {ckpt_path} step={step} epoch={start_epoch} best_val_loss={best_val_loss:.6f}")

    metrics_path = exp_dir / "metrics.jsonl"
    if step == 0 and metrics_path.exists():
        backup = exp_dir / f"metrics.jsonl.bak_{now_compact()}"
        os.replace(metrics_path, backup)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(args.seed) + 999)

    train_n = int(train_all.shape[0])

    # seen-Z mask computed from train tokens
    seen_z_mask = compute_seen_z_mask(train_all, pad_z=PAD_Z, z_vocab=model_spec.z_vocab, device=device)
    seen_list = torch.where(seen_z_mask)[0].tolist()
    print(f"seen Z in train (non-PAD): {seen_list}")

    def save_last(epoch_i: int):
        state = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict() if hasattr(scaler, "state_dict") else None,
            "step": int(step),
            "epoch": int(epoch_i),
            "best_val_loss": float(best_val_loss),
            "model_spec": asdict(model_spec),
            "manifest_spec": manifest.get("spec", {}),
            "args": vars(args),
        }
        save_checkpoint(exp_dir / "last.ckpt", state)

    def save_best(val_loss: float, epoch_i: int):
        state = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict() if hasattr(scaler, "state_dict") else None,
            "step": int(step),
            "epoch": int(epoch_i),
            "best_val_loss": float(val_loss),
            "model_spec": asdict(model_spec),
            "manifest_spec": manifest.get("spec", {}),
            "args": vars(args),
        }
        save_checkpoint(exp_dir / "best.ckpt", state)

    for epoch_i in range(start_epoch, int(args.epochs)):
        model.train()

        if train_all.device.type == "cuda":
            idx = torch.randperm(train_n, device=device, generator=gen)
        else:
            idx = torch.randperm(train_n, device="cpu")

        for b in range(0, train_n, int(args.batch_size)):
            batch_idx = idx[b: b + int(args.batch_size)]
            batch = train_all[batch_idx]
            if batch.device != device:
                batch = to_device_once(batch, device)

            pad_mask = build_pad_mask(batch, pad_z=PAD_Z)

            tokens_in, labels_z, labels_cx, labels_cy, labels_cz = mlm_mask_z_and_coords(
                tokens=batch,
                pad_mask=pad_mask,
                mask_z=MASK_Z,
                mask_prob=float(args.mask_prob),
                rng=gen,
                mask_mode=str(args.mask_mode),
                mask_coords=bool(args.mask_coords),
                coord_mask_value=coord_mask_value,
                coord_mask_strategy=str(args.coord_mask_strategy),
            )

            opt.zero_grad(set_to_none=True)

            with amp_autocast(bool(args.amp and device.type == "cuda")):
                out = model(tokens_in, key_padding_mask=pad_mask)
                logits_z = out["logits_z"]

                loss_z = F.cross_entropy(
                    logits_z.reshape(-1, logits_z.shape[-1]),
                    labels_z.reshape(-1),
                    ignore_index=-100,
                )

                loss_coord = torch.tensor(0.0, device=device)
                if args.mask_coords and (labels_cx is not None):
                    coord_losses = []
                    if int((labels_cx != -100).sum().item()) > 0:
                        coord_losses.append(
                            F.cross_entropy(out["logits_cx"].reshape(-1, out["logits_cx"].shape[-1]), labels_cx.reshape(-1), ignore_index=-100)
                        )
                    if int((labels_cy != -100).sum().item()) > 0:
                        coord_losses.append(
                            F.cross_entropy(out["logits_cy"].reshape(-1, out["logits_cy"].shape[-1]), labels_cy.reshape(-1), ignore_index=-100)
                        )
                    if int((labels_cz != -100).sum().item()) > 0:
                        coord_losses.append(
                            F.cross_entropy(out["logits_cz"].reshape(-1, out["logits_cz"].shape[-1]), labels_cz.reshape(-1), ignore_index=-100)
                        )
                    if len(coord_losses) > 0:
                        loss_coord = torch.stack(coord_losses).mean()

                loss = loss_z + float(args.coord_loss_weight) * loss_coord

            if device.type == "cuda" and args.amp:
                scaler.scale(loss).backward()
                if float(args.grad_clip) > 0:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if float(args.grad_clip) > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                opt.step()

            if (step % int(args.log_every)) == 0:
                mz = masked_metrics_z(logits_z, labels_z, seen_z_mask=seen_z_mask)
                if args.mask_coords and (labels_cx is not None):
                    mc = masked_metrics_coords(
                        out["logits_cx"], out["logits_cy"], out["logits_cz"],
                        labels_cx, labels_cy, labels_cz
                    )
                else:
                    mc = {
                        "coord_acc": 0.0, "coord_acc_x": 0.0, "coord_acc_y": 0.0, "coord_acc_z": 0.0,
                        "coord_n": 0.0, "coord_n_x": 0.0, "coord_n_y": 0.0, "coord_n_z": 0.0,
                    }

                rec = {
                    "time": time.time(),
                    "epoch": int(epoch_i),
                    "step": int(step),
                    "split": "train",
                    "loss": float(loss.item()),
                    "loss_z": float(loss_z.item()),
                    "loss_coord": float(loss_coord.item()),
                    "lr": float(opt.param_groups[0]["lr"]),
                    **mz,
                    **mc,
                    "mask_prob": float(args.mask_prob),
                    "mask_mode": str(args.mask_mode),
                    "mask_coords": bool(args.mask_coords),
                    "coord_mask_strategy": str(args.coord_mask_strategy),
                    "coord_loss_weight": float(args.coord_loss_weight),
                }

                # console log
                msg = (
                    f"epoch={epoch_i} step={step:6d} "
                    f"loss={rec['loss']:.4f} (z={rec['loss_z']:.4f}, c={rec['loss_coord']:.4f}) "
                    f"acc={rec['masked_acc']:.4f} real={rec['masked_acc_real']:.4f} empty={rec['masked_acc_empty']:.4f} "
                    f"seen={rec['masked_acc_seenZ']:.4f} unseen={rec['masked_acc_unseenZ']:.4f}"
                )
                if args.mask_coords:
                    msg += (
                        f" | coord_acc={rec['coord_acc']:.4f} "
                        f"(x={rec['coord_acc_x']:.4f}, y={rec['coord_acc_y']:.4f}, z={rec['coord_acc_z']:.4f})"
                    )
                print(msg)

                append_jsonl(metrics_path, rec)

            if int(args.eval_every) > 0 and step > 0 and (step % int(args.eval_every) == 0):
                ev = run_eval(
                    model=model,
                    val_tokens=val_all,
                    pad_z=PAD_Z,
                    mask_z=MASK_Z,
                    mask_prob=float(args.mask_prob),
                    mask_mode=str(args.mask_mode),
                    mask_coords=bool(args.mask_coords),
                    coord_mask_value=coord_mask_value,
                    coord_mask_strategy=str(args.coord_mask_strategy),
                    coord_loss_weight=float(args.coord_loss_weight),
                    batch_size=int(args.batch_size),
                    device=device,
                    amp_autocast=amp_autocast,
                    amp_enabled=bool(args.amp),
                    rng=gen,
                    seen_z_mask=seen_z_mask,
                )
                rec = {
                    "time": time.time(),
                    "epoch": int(epoch_i),
                    "step": int(step),
                    "split": "val",
                    **ev,
                    "mask_prob": float(args.mask_prob),
                    "mask_mode": str(args.mask_mode),
                    "mask_coords": bool(args.mask_coords),
                    "coord_mask_strategy": str(args.coord_mask_strategy),
                    "coord_loss_weight": float(args.coord_loss_weight),
                }

                msg = (
                    f"[eval] step={step:6d} "
                    f"val_loss={ev['val_loss']:.4f} (z={ev['val_loss_z']:.4f}, c={ev['val_loss_coord']:.4f}) "
                    f"acc={ev['val_masked_acc']:.4f} real={ev['val_masked_acc_real']:.4f} empty={ev['val_masked_acc_empty']:.4f} "
                    f"seen={ev['val_masked_acc_seenZ']:.4f} unseen={ev['val_masked_acc_unseenZ']:.4f}"
                )
                if args.mask_coords:
                    msg += (
                        f" | coord_acc={ev['val_coord_acc']:.4f} "
                        f"(x={ev['val_coord_acc_x']:.4f}, y={ev['val_coord_acc_y']:.4f}, z={ev['val_coord_acc_z']:.4f})"
                    )
                print(msg)

                append_jsonl(metrics_path, rec)

                if ev["val_loss"] < best_val_loss:
                    best_val_loss = float(ev["val_loss"])
                    save_best(best_val_loss, epoch_i)

            if int(args.save_every) > 0 and step > 0 and (step % int(args.save_every) == 0):
                save_last(epoch_i)

            step += 1

        save_last(epoch_i)

    # final eval (and update best here too)
    ev = run_eval(
        model=model,
        val_tokens=val_all,
        pad_z=PAD_Z,
        mask_z=MASK_Z,
        mask_prob=float(args.mask_prob),
        mask_mode=str(args.mask_mode),
        mask_coords=bool(args.mask_coords),
        coord_mask_value=coord_mask_value,
        coord_mask_strategy=str(args.coord_mask_strategy),
        coord_loss_weight=float(args.coord_loss_weight),
        batch_size=int(args.batch_size),
        device=device,
        amp_autocast=amp_autocast,
        amp_enabled=bool(args.amp),
        rng=gen,
        seen_z_mask=seen_z_mask,
    )

    if ev["val_loss"] < best_val_loss:
        best_val_loss = float(ev["val_loss"])
        save_best(best_val_loss, int(args.epochs))

    rec = {
        "time": time.time(),
        "epoch": int(args.epochs),
        "step": int(step),
        "split": "val_final",
        **ev,
        "best_val_loss": float(best_val_loss),
        "mask_prob": float(args.mask_prob),
        "mask_mode": str(args.mask_mode),
        "mask_coords": bool(args.mask_coords),
        "coord_mask_strategy": str(args.coord_mask_strategy),
        "coord_loss_weight": float(args.coord_loss_weight),
    }

    msg = (
        f"[final eval] val_loss={ev['val_loss']:.4f} (z={ev['val_loss_z']:.4f}, c={ev['val_loss_coord']:.4f}) "
        f"acc={ev['val_masked_acc']:.4f} real={ev['val_masked_acc_real']:.4f} empty={ev['val_masked_acc_empty']:.4f} "
        f"seen={ev['val_masked_acc_seenZ']:.4f} unseen={ev['val_masked_acc_unseenZ']:.4f} "
        f"best_val_loss={best_val_loss:.4f}"
    )
    if args.mask_coords:
        msg += (
            f" | coord_acc={ev['val_coord_acc']:.4f} "
            f"(x={ev['val_coord_acc_x']:.4f}, y={ev['val_coord_acc_y']:.4f}, z={ev['val_coord_acc_z']:.4f})"
        )
    print(msg)

    append_jsonl(metrics_path, rec)

    save_last(int(args.epochs))
    print("done.")


if __name__ == "__main__":
    main()
