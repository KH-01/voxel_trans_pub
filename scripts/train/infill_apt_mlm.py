#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
E-6: APT MLM iterative infill inference / evaluation

Adds (over E-5):
- Iterative infill: repeat predict -> fill -> predict ... for --steps
- Sampling controls:
  * --temperature (0 => argmax)
  * --topk (0 => disabled)
- Step-wise metrics:
  * Z masked accuracy
  * coord masked accuracy (total + per-axis)
  * strict token match (Z and all masked coords correct) for masked-Z positions
- AMP-aware + microbatch-capable to avoid OOM

Usage example:
python scripts/train/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda --batch-size 64 --micro-batch-size 64 \
  --split val --num-batches 20 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --steps 10 --temperature 0.0 --topk 0 \
  --seed 0 --show-examples 2 --amp
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# -------------------------
# sys.path: make "src/" visible when running "python scripts/..."
# -------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# -------------------------
# Utilities
# -------------------------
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


def np_to_torch_u8(x: np.ndarray, copy: bool = True) -> torch.Tensor:
    if copy:
        x = np.array(x, copy=True)
    return torch.from_numpy(x)  # uint8


def build_pad_mask(tokens: torch.Tensor, pad_z: int) -> torch.Tensor:
    return (tokens[..., 0] == int(pad_z))


def build_mlm_candidates(tokens: torch.Tensor, pad_mask: torch.Tensor, mask_mode: str) -> torch.Tensor:
    cand = ~pad_mask
    if mask_mode == "real":
        cand = cand & (tokens[..., 0] != 0)
    return cand


def autocast_ctx(device: torch.device, enabled: bool):
    if not (enabled and device.type == "cuda"):
        return nullcontext()
    try:
        from torch.amp import autocast  # torch>=2.x
        return autocast(device_type="cuda", enabled=True)
    except Exception:
        from torch.cuda.amp import autocast  # fallback
        return autocast(enabled=True)


# -------------------------
# Masking (must match training policy)
# -------------------------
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
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """
    Apply masking once. Returns:
      tokens_in: masked input tokens
      labels_z: [B,N] with -100 where ignored, else gt Z
      labels_cx/cy/cz: [B,N] with -100 where ignored, else gt coord (if mask_coords)
      mask_pos: bool [B,N], positions where Z was masked (the "main" masked tokens)
    """
    device = tokens.device
    B, N, _ = tokens.shape

    candidates = build_mlm_candidates(tokens, pad_mask, mask_mode=mask_mode)
    r = torch.rand((B, N), device=device, generator=rng)
    mask_pos = candidates & (r < float(mask_prob))

    labels_z = torch.full((B, N), -100, dtype=torch.long, device=device)
    z0 = tokens[..., 0].long()
    labels_z[mask_pos] = z0[mask_pos]

    tokens_in = tokens.clone()
    if tokens_in.dtype == torch.uint8:
        tokens_in[..., 0][mask_pos] = torch.tensor(int(mask_z), dtype=torch.uint8, device=device)
    else:
        tokens_in[..., 0][mask_pos] = int(mask_z)

    if not mask_coords:
        return tokens_in, labels_z, None, None, None, mask_pos

    cx0 = tokens[..., 1].long()
    cy0 = tokens[..., 2].long()
    cz0 = tokens[..., 3].long()

    labels_cx = torch.full((B, N), -100, dtype=torch.long, device=device)
    labels_cy = torch.full((B, N), -100, dtype=torch.long, device=device)
    labels_cz = torch.full((B, N), -100, dtype=torch.long, device=device)

    cmv = int(coord_mask_value)

    if coord_mask_strategy == "all_axes":
        labels_cx[mask_pos] = cx0[mask_pos]
        labels_cy[mask_pos] = cy0[mask_pos]
        labels_cz[mask_pos] = cz0[mask_pos]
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
        axis = torch.randint(0, 3, (B, N), device=device, generator=rng)
        mx = mask_pos & (axis == 0)
        my = mask_pos & (axis == 1)
        mz = mask_pos & (axis == 2)

        labels_cx[mx] = cx0[mx]
        labels_cy[my] = cy0[my]
        labels_cz[mz] = cz0[mz]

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

    return tokens_in, labels_z, labels_cx, labels_cy, labels_cz, mask_pos


# -------------------------
# Sampling: temperature + topk
# -------------------------
def _topk_filter(logits: torch.Tensor, topk: int) -> torch.Tensor:
    if topk <= 0 or topk >= logits.size(-1):
        return logits
    v, _ = torch.topk(logits, k=topk, dim=-1)
    kth = v[..., -1].unsqueeze(-1)  # threshold
    return torch.where(logits < kth, torch.tensor(float("-inf"), device=logits.device, dtype=logits.dtype), logits)


def sample_ids_from_logits(
    logits: torch.Tensor,
    temperature: float,
    topk: int,
    rng: Optional[torch.Generator],
) -> torch.Tensor:
    """
    logits: [..., V]
    returns: [...], int64 ids
    """
    if temperature is None:
        temperature = 0.0
    t = float(temperature)

    if t <= 0.0:
        return logits.argmax(dim=-1)

    l = logits / t
    l = _topk_filter(l, int(topk))
    probs = torch.softmax(l, dim=-1)
    # multinomial expects 2D; flatten
    flat = probs.reshape(-1, probs.size(-1))
    idx = torch.multinomial(flat, num_samples=1, generator=rng).squeeze(-1)
    return idx.reshape(probs.shape[:-1])


# -------------------------
# Model (must match training architecture E-4)
# -------------------------
@dataclass
class APTModelSpec:
    d_model: int
    nhead: int
    num_layers: int
    dim_feedforward: int
    dropout: float
    norm_first: bool
    z_vocab: int
    pad_z: int
    mask_z: int


class CrystalPositionalEmbedding(nn.Module):
    def __init__(self, N: int, d_model: int):
        super().__init__()
        self.N = int(N)
        self.ex = nn.Embedding(self.N + 1, d_model)
        self.ey = nn.Embedding(self.N + 1, d_model)
        self.ez = nn.Embedding(self.N + 1, d_model)

    def forward(self, nx: torch.Tensor, ny: torch.Tensor, nz: torch.Tensor) -> torch.Tensor:
        return self.ex(nx) + self.ey(ny) + self.ez(nz)


class CrystalInputLayer(nn.Module):
    def __init__(self, N: int, spec: APTModelSpec):
        super().__init__()
        self.N = int(N)
        self.spec = spec
        self.z_emb = nn.Embedding(spec.z_vocab, spec.d_model, padding_idx=spec.pad_z)
        self.pos_emb = CrystalPositionalEmbedding(N=self.N, d_model=spec.d_model)
        self.dropout = nn.Dropout(spec.dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tok = tokens.long() if tokens.dtype != torch.long else tokens
        z = tok[..., 0].clamp_min(0)
        nx = tok[..., 1].clamp_min(0).clamp_max(self.N)
        ny = tok[..., 2].clamp_min(0).clamp_max(self.N)
        nz = tok[..., 3].clamp_min(0).clamp_max(self.N)
        return self.dropout(self.z_emb(z) + self.pos_emb(nx, ny, nz))


class APTEncoderForMLM(nn.Module):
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
        x = self.input_layer(tokens)
        h = self.encoder(x, src_key_padding_mask=key_padding_mask)
        return {
            "logits_z": self.z_head(h),
            "logits_cx": self.cx_head(h),
            "logits_cy": self.cy_head(h),
            "logits_cz": self.cz_head(h),
        }


def load_ckpt(path: Path) -> Dict:
    return torch.load(str(path), map_location="cpu")


def resolve_ckpt(ckpt: str) -> Path:
    p = Path(ckpt)
    if p.is_dir():
        cand = p / "best.ckpt"
        if not cand.exists():
            cand = p / "last.ckpt"
        if not cand.exists():
            raise FileNotFoundError(f"no best.ckpt/last.ckpt under: {p}")
        return cand
    if not p.exists():
        raise FileNotFoundError(f"ckpt not found: {p}")
    return p


# -------------------------
# Metrics (per step)
# -------------------------
@torch.no_grad()
def eval_batch_step(
    out: Dict[str, torch.Tensor],
    labels_z: torch.Tensor,
    labels_cx: Optional[torch.Tensor],
    labels_cy: Optional[torch.Tensor],
    labels_cz: Optional[torch.Tensor],
) -> Dict[str, float]:
    # Z
    logits_z = out["logits_z"]
    pred_z = logits_z.argmax(dim=-1)
    mz = (labels_z != -100)
    n_z = int(mz.sum().item())
    acc_z = float((pred_z[mz] == labels_z[mz]).float().mean().item()) if n_z > 0 else 0.0

    # coords
    def axis_acc(logits, labels):
        m = (labels != -100)
        n = int(m.sum().item())
        if n == 0:
            return 0.0, 0, 0
        pred = logits.argmax(dim=-1)
        correct = int((pred[m] == labels[m]).sum().item())
        return float(correct / n), n, correct

    acc_c = 0.0
    n_c = 0
    acc_x = acc_y = acc_zc = 0.0
    n_x = n_y = n_zc = 0

    if labels_cx is not None:
        acc_x, n_x, cx_ok = axis_acc(out["logits_cx"], labels_cx)
        acc_y, n_y, cy_ok = axis_acc(out["logits_cy"], labels_cy)
        acc_zc, n_zc, cz_ok = axis_acc(out["logits_cz"], labels_cz)
        n_c = n_x + n_y + n_zc
        if n_c > 0:
            acc_c = float((cx_ok + cy_ok + cz_ok) / n_c)

    # strict token match on masked-Z positions:
    strict = 0.0
    if n_z > 0:
        ok = (pred_z == labels_z) | (~mz)
        if labels_cx is not None:
            pcx = out["logits_cx"].argmax(dim=-1)
            pcy = out["logits_cy"].argmax(dim=-1)
            pcz = out["logits_cz"].argmax(dim=-1)
            ok = ok & ((pcx == labels_cx) | (labels_cx == -100))
            ok = ok & ((pcy == labels_cy) | (labels_cy == -100))
            ok = ok & ((pcz == labels_cz) | (labels_cz == -100))
        strict = float(ok[mz].float().mean().item())

    return {
        "z_acc": float(acc_z),
        "z_n": float(n_z),
        "coord_acc": float(acc_c),
        "coord_n": float(n_c),
        "coord_acc_x": float(acc_x),
        "coord_n_x": float(n_x),
        "coord_acc_y": float(acc_y),
        "coord_n_y": float(n_y),
        "coord_acc_z": float(acc_zc),
        "coord_n_z": float(n_zc),
        "strict_token_acc": float(strict),
    }


def _accumulate_sums(sums: Dict[str, float], m: Dict[str, float]) -> None:
    # weighted sums for accuracies
    sums["z_acc"] += m["z_acc"] * m["z_n"]
    sums["z_n"] += m["z_n"]

    sums["coord_acc"] += m["coord_acc"] * m["coord_n"]
    sums["coord_n"] += m["coord_n"]

    sums["coord_acc_x"] += m["coord_acc_x"] * m["coord_n_x"]
    sums["coord_n_x"] += m["coord_n_x"]
    sums["coord_acc_y"] += m["coord_acc_y"] * m["coord_n_y"]
    sums["coord_n_y"] += m["coord_n_y"]
    sums["coord_acc_z"] += m["coord_acc_z"] * m["coord_n_z"]
    sums["coord_n_z"] += m["coord_n_z"]

    sums["strict_token_acc"] += m["strict_token_acc"] * m["z_n"]


def _finalize_sums(sums: Dict[str, float]) -> Dict[str, float]:
    def safe_div(a, b):
        return float(a / b) if b > 0 else 0.0

    return {
        "z_acc": safe_div(sums["z_acc"], sums["z_n"]),
        "z_n": sums["z_n"],
        "coord_acc": safe_div(sums["coord_acc"], sums["coord_n"]),
        "coord_n": sums["coord_n"],
        "coord_acc_x": safe_div(sums["coord_acc_x"], sums["coord_n_x"]),
        "coord_n_x": sums["coord_n_x"],
        "coord_acc_y": safe_div(sums["coord_acc_y"], sums["coord_n_y"]),
        "coord_n_y": sums["coord_n_y"],
        "coord_acc_z": safe_div(sums["coord_acc_z"], sums["coord_n_z"]),
        "coord_n_z": sums["coord_n_z"],
        "strict_token_acc": safe_div(sums["strict_token_acc"], sums["z_n"]),
    }


def _new_sums() -> Dict[str, float]:
    return {
        "z_acc": 0.0,
        "z_n": 0.0,
        "coord_acc": 0.0,
        "coord_n": 0.0,
        "coord_acc_x": 0.0,
        "coord_n_x": 0.0,
        "coord_acc_y": 0.0,
        "coord_n_y": 0.0,
        "coord_acc_z": 0.0,
        "coord_n_z": 0.0,
        "strict_token_acc": 0.0,
    }


# -------------------------
# Iterative infill core (per microbatch)
# -------------------------
@torch.no_grad()
def iterative_infill_microbatch(
    model: nn.Module,
    tokens_in: torch.Tensor,
    pad_mask: torch.Tensor,
    mask_pos: torch.Tensor,
    labels_z: torch.Tensor,
    labels_cx: Optional[torch.Tensor],
    labels_cy: Optional[torch.Tensor],
    labels_cz: Optional[torch.Tensor],
    steps: int,
    temperature: float,
    topk: int,
    rng: Optional[torch.Generator],
    device: torch.device,
    amp: bool,
) -> Tuple[torch.Tensor, Dict[int, Dict[str, float]]]:
    """
    Runs iterative refinement for one microbatch.
    Returns:
      tokens_filled (final)
      metrics_by_step: dict step_idx(1..steps) -> metrics
    """
    metrics_by_step: Dict[int, Dict[str, float]] = {}
    cur = tokens_in

    for s in range(1, int(steps) + 1):
        with autocast_ctx(device, enabled=bool(amp)):
            out = model(cur, key_padding_mask=pad_mask)

        # compute metrics for this step on current predictions
        m = eval_batch_step(out, labels_z, labels_cx, labels_cy, labels_cz)
        metrics_by_step[s] = m

        # sample predictions (only for masked positions / masked axes)
        # Z: update at mask_pos
        pred_z = sample_ids_from_logits(out["logits_z"], temperature=temperature, topk=topk, rng=rng)

        # coords: update at axis masks (labels != -100)
        if labels_cx is not None:
            pred_cx = sample_ids_from_logits(out["logits_cx"], temperature=temperature, topk=topk, rng=rng)
            pred_cy = sample_ids_from_logits(out["logits_cy"], temperature=temperature, topk=topk, rng=rng)
            pred_cz = sample_ids_from_logits(out["logits_cz"], temperature=temperature, topk=topk, rng=rng)
        else:
            pred_cx = pred_cy = pred_cz = None

        # apply updates (in-place on a clone to keep types clean)
        nxt = cur.clone()

        # do not touch PAD positions
        valid = ~pad_mask

        # Z update
        upd_z = mask_pos & valid
        if nxt.dtype == torch.uint8:
            nxt[..., 0][upd_z] = pred_z[upd_z].to(torch.uint8)
        else:
            nxt[..., 0][upd_z] = pred_z[upd_z].to(nxt.dtype)

        # coord updates (only where label != -100)
        if labels_cx is not None and pred_cx is not None:
            mx = (labels_cx != -100) & valid
            my = (labels_cy != -100) & valid
            mz = (labels_cz != -100) & valid

            if nxt.dtype == torch.uint8:
                nxt[..., 1][mx] = pred_cx[mx].to(torch.uint8)
                nxt[..., 2][my] = pred_cy[my].to(torch.uint8)
                nxt[..., 3][mz] = pred_cz[mz].to(torch.uint8)
            else:
                nxt[..., 1][mx] = pred_cx[mx].to(nxt.dtype)
                nxt[..., 2][my] = pred_cy[my].to(nxt.dtype)
                nxt[..., 3][mz] = pred_cz[mz].to(nxt.dtype)

        cur = nxt

    return cur, metrics_by_step


# -------------------------
# Main
# -------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=str)
    ap.add_argument("--ckpt", required=True, type=str)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])

    ap.add_argument("--device", default="cuda", type=str)
    ap.add_argument("--batch-size", default=64, type=int)
    ap.add_argument("--micro-batch-size", default=0, type=int, help="0 => use batch-size")
    ap.add_argument("--num-batches", default=20, type=int, help="how many batches to evaluate (0=all)")
    ap.add_argument("--seed", default=0, type=int)

    ap.add_argument("--mask-prob", default=0.15, type=float)
    ap.add_argument("--mask-mode", default="real", choices=["all", "real"])
    ap.add_argument("--mask-coords", action="store_true")
    ap.add_argument("--coord-mask-strategy", default="one_axis", choices=["one_axis", "all_axes"])

    ap.add_argument("--steps", default=1, type=int, help="iterative refinement steps (>=1)")
    ap.add_argument("--temperature", default=0.0, type=float, help="0 => argmax; >0 => sampling")
    ap.add_argument("--topk", default=0, type=int, help="0 => disabled; else sample from top-k")

    ap.add_argument("--shuffle", action="store_true", help="shuffle samples before batching")
    ap.add_argument("--show-examples", default=2, type=int, help="print a few example masked positions (from first microbatch)")
    ap.add_argument("--amp", action="store_true", help="mixed precision inference (cuda only)")
    ap.add_argument("--tf32", action="store_true", help="allow TF32 (cuda only)")

    args = ap.parse_args()

    device = resolve_device(args.device)

    if device.type == "cuda" and bool(args.tf32):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir)
    manifest = load_manifest(data_dir)

    N = int(manifest["spec"]["N"])
    PAD_Z = int(manifest["spec"]["special_tokens"]["PAD"][0])
    MASK_Z = int(manifest["spec"]["special_tokens"]["MASK"][0])
    coord_mask_value = int(N)  # use manifest N as coord mask value

    # load data (CPU)
    arr = load_split_npy(data_dir, args.split)
    tokens_all = np_to_torch_u8(arr, copy=True)  # CPU tensor uint8

    # load ckpt
    ckpt_path = resolve_ckpt(args.ckpt)
    ck = load_ckpt(ckpt_path)

    ms = ck.get("model_spec", None)
    if ms is None:
        raise RuntimeError("ckpt has no model_spec")
    model_spec = APTModelSpec(**ms)

    model = APTEncoderForMLM(N=N, model_spec=model_spec).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    # RNGs
    gen = torch.Generator(device=device)
    gen.manual_seed(int(args.seed) + 999)

    n = int(tokens_all.shape[0])
    bs = int(args.batch_size)
    mbs = int(args.micro_batch_size) if int(args.micro_batch_size) > 0 else bs
    if mbs > bs:
        raise ValueError("--micro-batch-size must be <= --batch-size")

    # permutation
    if args.shuffle:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(args.seed)))
    else:
        perm = torch.arange(n)

    # step-wise accumulators
    steps = int(max(1, args.steps))
    sums_by_step: Dict[int, Dict[str, float]] = {s: _new_sums() for s in range(1, steps + 1)}

    # header
    print("=== E-6 infill eval (iterative refinement, AMP-aware, microbatch-capable) ===")
    print("ckpt:", ckpt_path)
    print("split:", args.split)
    print(f"device={device.type} amp={bool(args.amp)} tf32={bool(args.tf32)}")
    print(f"N={N} PAD_Z={PAD_Z} MASK_Z={MASK_Z} coord_mask_value={coord_mask_value}")
    print(
        f"mask_prob={args.mask_prob} mask_mode={args.mask_mode} "
        f"mask_coords={bool(args.mask_coords)} coord_mask_strategy={args.coord_mask_strategy}"
    )
    print(f"steps={steps} temperature={args.temperature} topk={args.topk}")
    print(
        f"batch_size={bs} micro_batch_size={mbs} num_batches={args.num_batches} shuffle={bool(args.shuffle)}"
    )

    num_batches = 0
    shown = 0

    for bi in range(0, n, bs):
        if int(args.num_batches) > 0 and num_batches >= int(args.num_batches):
            break

        idx = perm[bi : bi + bs]
        batch_cpu = tokens_all[idx]  # CPU
        # process in microbatches to reduce peak memory
        for mj in range(0, batch_cpu.shape[0], mbs):
            micro_cpu = batch_cpu[mj : mj + mbs]
            batch = to_device_once(micro_cpu, device)

            pad_mask = build_pad_mask(batch, pad_z=PAD_Z)

            # apply masking ONCE (fixed masked positions for all iterative steps)
            tokens_in, labels_z, labels_cx, labels_cy, labels_cz, mask_pos = mlm_mask_z_and_coords(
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

            # show examples from first microbatch (before refinement)
            if int(args.show_examples) > 0 and shown < int(args.show_examples):
                mp0 = mask_pos[0]
                if int(mp0.sum().item()) > 0:
                    where = torch.where(mp0)[0][:10].tolist()
                    print("\n[example] first sample masked positions:", where)
                    for pos in where:
                        gt = batch[0, pos].tolist()
                        inp = tokens_in[0, pos].tolist()
                        print(f"  pos={pos:3d}  inp={inp}  gt={gt}")
                    shown += 1

            # iterative refinement on this microbatch
            _, metrics_by_step = iterative_infill_microbatch(
                model=model,
                tokens_in=tokens_in,
                pad_mask=pad_mask,
                mask_pos=mask_pos,
                labels_z=labels_z,
                labels_cx=labels_cx,
                labels_cy=labels_cy,
                labels_cz=labels_cz,
                steps=steps,
                temperature=float(args.temperature),
                topk=int(args.topk),
                rng=gen,
                device=device,
                amp=bool(args.amp),
            )

            # accumulate step-wise metrics
            for s in range(1, steps + 1):
                _accumulate_sums(sums_by_step[s], metrics_by_step[s])

        num_batches += 1

        # step-wise progress print per batch (optional; keep compact)
        # Print only every few batches if you want; for now: do nothing.

    # finalize and print step-wise summaries
    print("\n=== E-6 step-wise summary (masked positions) ===")
    print(f"batches: {num_batches}  batch_size: {bs}  micro_batch_size: {mbs}")
    best_strict = (-1.0, 1)  # (value, step)
    for s in range(1, steps + 1):
        r = _finalize_sums(sums_by_step[s])
        if r["strict_token_acc"] > best_strict[0]:
            best_strict = (r["strict_token_acc"], s)

        if bool(args.mask_coords):
            print(
                f"step={s:2d} | "
                f"Z acc={r['z_acc']:.4f} (n={int(r['z_n'])}) | "
                f"Coord acc={r['coord_acc']:.4f} (n={int(r['coord_n'])}) "
                f"(x={r['coord_acc_x']:.4f}, y={r['coord_acc_y']:.4f}, z={r['coord_acc_z']:.4f}) | "
                f"Strict={r['strict_token_acc']:.4f}"
            )
        else:
            print(
                f"step={s:2d} | "
                f"Z acc={r['z_acc']:.4f} (n={int(r['z_n'])}) | "
                f"Strict={r['strict_token_acc']:.4f}"
            )

    print("\n=== E-6 final ===")
    print("ckpt:", ckpt_path)
    print(f"best_strict: {best_strict[0]:.4f} at step={best_strict[1]}")
    print("done.")


if __name__ == "__main__":
    main()
