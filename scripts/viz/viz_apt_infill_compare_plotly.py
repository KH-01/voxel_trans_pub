#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare GT vs Masked Input vs Prediction in Plotly 3D.

Usage:
python scripts/viz/viz_apt_infill_compare_plotly.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --split val --index 0 \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --device cuda --amp \
  --out runs/apt_mlm/zoo_file_infill_mt_v1/viz/compare_val_0000.html
"""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def resolve_device(s: str) -> torch.device:
    s = str(s).lower().strip()
    if s in ("cuda","gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        return torch.device("cuda")
    return torch.device(s)

def autocast_ctx(device: torch.device, enabled: bool):
    if not (enabled and device.type == "cuda"):
        return nullcontext()
    try:
        from torch.amp import autocast
        return autocast(device_type="cuda", enabled=True)
    except Exception:
        from torch.cuda.amp import autocast
        return autocast(enabled=True)

def load_manifest(data_dir: Path) -> dict:
    with open(data_dir / "manifest.json", "r", encoding="utf-8") as f:
        return json.load(f)

def load_ckpt(path: Path) -> dict:
    return torch.load(str(path), map_location="cpu")

def resolve_ckpt(p: str) -> Path:
    pp = Path(p)
    if pp.is_dir():
        cand = pp / "best.ckpt"
        if not cand.exists():
            cand = pp / "last.ckpt"
        if not cand.exists():
            raise FileNotFoundError(f"no best/last under {pp}")
        return cand
    if not pp.exists():
        raise FileNotFoundError(pp)
    return pp

def build_pad_mask(tokens: torch.Tensor, pad_z: int) -> torch.Tensor:
    return tokens[...,0].eq(int(pad_z))

def build_mlm_candidates(tokens: torch.Tensor, pad_mask: torch.Tensor, mask_mode: str) -> torch.Tensor:
    cand = ~pad_mask
    if mask_mode == "real":
        cand = cand & (tokens[...,0] != 0)
    return cand

def mlm_mask_z_and_coords(tokens, pad_mask, mask_z, mask_prob, rng, mask_mode,
                          mask_coords, coord_mask_value, coord_mask_strategy):
    device = tokens.device
    B, N, _ = tokens.shape
    candidates = build_mlm_candidates(tokens, pad_mask, mask_mode)
    r = torch.rand((B,N), device=device, generator=rng)
    mask_pos = candidates & (r < float(mask_prob))

    labels_z = torch.full((B,N), -100, dtype=torch.long, device=device)
    z0 = tokens[...,0].long()
    labels_z[mask_pos] = z0[mask_pos]

    tin = tokens.clone()
    if tin.dtype == torch.uint8:
        tin[...,0][mask_pos] = torch.tensor(int(mask_z), dtype=torch.uint8, device=device)
    else:
        tin[...,0][mask_pos] = int(mask_z)

    labels_cx = labels_cy = labels_cz = None
    if not mask_coords:
        return tin, labels_z, None, None, None, mask_pos

    cx0, cy0, cz0 = tokens[...,1].long(), tokens[...,2].long(), tokens[...,3].long()
    labels_cx = torch.full((B,N), -100, dtype=torch.long, device=device)
    labels_cy = torch.full((B,N), -100, dtype=torch.long, device=device)
    labels_cz = torch.full((B,N), -100, dtype=torch.long, device=device)
    cmv = int(coord_mask_value)

    if coord_mask_strategy == "all_axes":
        labels_cx[mask_pos] = cx0[mask_pos]
        labels_cy[mask_pos] = cy0[mask_pos]
        labels_cz[mask_pos] = cz0[mask_pos]
        if tin.dtype == torch.uint8:
            v = torch.tensor(cmv, dtype=torch.uint8, device=device)
            tin[...,1][mask_pos] = v; tin[...,2][mask_pos] = v; tin[...,3][mask_pos] = v
        else:
            tin[...,1][mask_pos] = cmv; tin[...,2][mask_pos] = cmv; tin[...,3][mask_pos] = cmv

    elif coord_mask_strategy == "one_axis":
        axis = torch.randint(0,3,(B,N), device=device, generator=rng)
        mx = mask_pos & (axis==0)
        my = mask_pos & (axis==1)
        mz = mask_pos & (axis==2)
        labels_cx[mx] = cx0[mx]; labels_cy[my] = cy0[my]; labels_cz[mz] = cz0[mz]
        if tin.dtype == torch.uint8:
            v = torch.tensor(cmv, dtype=torch.uint8, device=device)
            tin[...,1][mx] = v; tin[...,2][my] = v; tin[...,3][mz] = v
        else:
            tin[...,1][mx] = cmv; tin[...,2][my] = cmv; tin[...,3][mz] = cmv
    else:
        raise ValueError(coord_mask_strategy)

    return tin, labels_z, labels_cx, labels_cy, labels_cz, mask_pos

# --- model (same spec as your E-4/E-6 checkpoints) ---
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
        self.ex = nn.Embedding(self.N+1, d_model)
        self.ey = nn.Embedding(self.N+1, d_model)
        self.ez = nn.Embedding(self.N+1, d_model)
    def forward(self, x, y, z):
        return self.ex(x) + self.ey(y) + self.ez(z)

class CrystalInputLayer(nn.Module):
    def __init__(self, N: int, spec: APTModelSpec):
        super().__init__()
        self.N = int(N)
        self.z_emb = nn.Embedding(spec.z_vocab, spec.d_model, padding_idx=spec.pad_z)
        self.pos_emb = CrystalPositionalEmbedding(self.N, spec.d_model)
        self.dropout = nn.Dropout(spec.dropout)
    def forward(self, tokens):
        t = tokens.long() if tokens.dtype != torch.long else tokens
        z = t[...,0].clamp_min(0)
        x = t[...,1].clamp_min(0).clamp_max(self.N)
        y = t[...,2].clamp_min(0).clamp_max(self.N)
        zz = t[...,3].clamp_min(0).clamp_max(self.N)
        return self.dropout(self.z_emb(z) + self.pos_emb(x,y,zz))

class APTEncoderForMLM(nn.Module):
    def __init__(self, N: int, spec: APTModelSpec):
        super().__init__()
        self.N = int(N)
        self.input_layer = CrystalInputLayer(self.N, spec)
        enc = nn.TransformerEncoderLayer(
            d_model=spec.d_model, nhead=spec.nhead,
            dim_feedforward=spec.dim_feedforward,
            dropout=spec.dropout, batch_first=True,
            norm_first=spec.norm_first, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=spec.num_layers)
        self.z_head = nn.Linear(spec.d_model, spec.z_vocab)
        coord_vocab = self.N + 1
        self.cx_head = nn.Linear(spec.d_model, coord_vocab)
        self.cy_head = nn.Linear(spec.d_model, coord_vocab)
        self.cz_head = nn.Linear(spec.d_model, coord_vocab)

    def forward(self, tokens, key_padding_mask):
        x = self.input_layer(tokens)
        h = self.encoder(x, src_key_padding_mask=key_padding_mask)
        return {
            "logits_z": self.z_head(h),
            "logits_cx": self.cx_head(h),
            "logits_cy": self.cy_head(h),
            "logits_cz": self.cz_head(h),
        }

def scatter_from_tokens(tok_np: np.ndarray, title: str, pad_z: int, show_empty: bool):
    z = tok_np[:,0].astype(np.int32)
    x = tok_np[:,1].astype(np.int32)
    y = tok_np[:,2].astype(np.int32)
    zz = tok_np[:,3].astype(np.int32)
    valid = (z != pad_z)
    if not show_empty:
        valid &= (z != 0)
    z,x,y,zz = z[valid], x[valid], y[valid], zz[valid]
    return go.Scatter3d(
        x=x, y=y, z=zz, mode="markers",
        marker=dict(size=4, color=z, colorscale="Viridis", showscale=True, opacity=0.9),
        name=title,
        hovertemplate="Z=%{marker.color}<br>x=%{x} y=%{y} z=%{z}<extra></extra>",
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["train","val","test"])
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--mask-prob", type=float, default=0.15)
    ap.add_argument("--mask-mode", default="real", choices=["all","real"])
    ap.add_argument("--mask-coords", action="store_true")
    ap.add_argument("--coord-mask-strategy", default="one_axis", choices=["one_axis","all_axes"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--show-empty", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = resolve_device(args.device)
    data_dir = Path(args.data_dir)
    mani = load_manifest(data_dir)
    N = int(mani["spec"]["N"])
    PAD_Z = int(mani["spec"]["special_tokens"]["PAD"][0])
    MASK_Z = int(mani["spec"]["special_tokens"]["MASK"][0])
    coord_mask_value = int(N)

    arr = np.load(str(data_dir / f"{args.split}.npy"), mmap_mode="r")
    gt = np.array(arr[int(args.index)], copy=True)  # [nmax,4]

    ckpt_path = resolve_ckpt(args.ckpt)
    ck = load_ckpt(ckpt_path)
    ms = ck["model_spec"]
    spec = APTModelSpec(**ms)

    model = APTEncoderForMLM(N=N, spec=spec).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()

    rng = torch.Generator(device=device).manual_seed(int(args.seed) + 999)

    batch = torch.from_numpy(gt).unsqueeze(0).to(device=device, non_blocking=True)  # [1,nmax,4]
    pad_mask = build_pad_mask(batch, PAD_Z)

    tokens_in, labels_z, lc_x, lc_y, lc_z, mask_pos = mlm_mask_z_and_coords(
        tokens=batch, pad_mask=pad_mask, mask_z=MASK_Z, mask_prob=args.mask_prob, rng=rng,
        mask_mode=args.mask_mode, mask_coords=args.mask_coords,
        coord_mask_value=coord_mask_value, coord_mask_strategy=args.coord_mask_strategy
    )

    with autocast_ctx(device, args.amp):
        out = model(tokens_in, key_padding_mask=pad_mask)

    # one-pass argmax prediction only on masked positions (for display)
    pred = tokens_in.clone()
    mp = mask_pos[0]  # [nmax]
    pred_z = out["logits_z"][0].argmax(dim=-1)
    pred_cx = out["logits_cx"][0].argmax(dim=-1)
    pred_cy = out["logits_cy"][0].argmax(dim=-1)
    pred_cz = out["logits_cz"][0].argmax(dim=-1)

    pred[0,:,0][mp] = pred_z[mp].to(pred.dtype)
    if args.mask_coords:
        # fill axes that were labeled
        if lc_x is not None:
            mx = (lc_x[0] != -100)
            my = (lc_y[0] != -100)
            mz = (lc_z[0] != -100)
            pred[0,:,1][mx] = pred_cx[mx].to(pred.dtype)
            pred[0,:,2][my] = pred_cy[my].to(pred.dtype)
            pred[0,:,3][mz] = pred_cz[mz].to(pred.dtype)

    gt_np = gt
    masked_np = tokens_in[0].detach().cpu().numpy()
    pred_np = pred[0].detach().cpu().numpy()

    fig = make_subplots(
        rows=1, cols=3,
        specs=[[{"type":"scene"},{"type":"scene"},{"type":"scene"}]],
        subplot_titles=("GT", "Masked input", "Pred (1-pass)")
    )
    fig.add_trace(scatter_from_tokens(gt_np, "GT", PAD_Z, args.show_empty), row=1, col=1)
    fig.add_trace(scatter_from_tokens(masked_np, "Masked", PAD_Z, args.show_empty), row=1, col=2)
    fig.add_trace(scatter_from_tokens(pred_np, "Pred", PAD_Z, args.show_empty), row=1, col=3)

    fig.update_layout(
        title=f"Infill compare: split={args.split} idx={args.index} mask_prob={args.mask_prob} mode={args.mask_mode} coords={args.mask_coords}",
        margin=dict(l=0,r=0,b=0,t=60),
    )
    # unify axes
    for i in range(1,4):
        scene = f"scene{i}" if i > 1 else "scene"
        fig.layout[scene].update(
            xaxis=dict(range=[0,N], title="x"),
            yaxis=dict(range=[0,N], title="y"),
            zaxis=dict(range=[0,N], title="z"),
            aspectmode="cube"
        )

    out = Path(args.out) if args.out else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out), include_plotlyjs="cdn")
        print("saved:", out)
    else:
        fig.show()

if __name__ == "__main__":
    main()
