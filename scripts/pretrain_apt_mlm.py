#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
APT MLM pretraining (experiment-ready) with E-2 support.

E-2:
- --mask-coords : when masking a token, also hide its (nx, ny, nz) by setting them to coord_mask_value = manifest["spec"]["N"].
  This forces the model to use surrounding context rather than "coordinate -> element" lookup.

Also includes:
- masked_acc breakdown (total / real / empty / seenZ / unseenZ)
- runs/apt_mlm/<exp_name>/ layout:
  config.json, metrics.jsonl, last.ckpt, best.ckpt
- resume support
- preload-device gpu/cpu to avoid repeated transfers
- safer AMP wrapper for multiple torch versions
- Ctrl-C saves last.ckpt before exit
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
    """
    Prefer project seed util if available; fallback to numpy/torch.
    """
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
# Minimal model blocks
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

        # NOTE: coords can be N (reserved for PAD/coord-mask), embedding supports [0..N]
        z = tok[..., 0].clamp_min(0)
        nx = tok[..., 1].clamp_min(0)
        ny = tok[..., 2].clamp_min(0)
        nz = tok[..., 3].clamp_min(0)

        x = self.z_emb(z) + self.pos_emb(nx, ny, nz)
        return self.dropout(x)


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
        self.lm_head = nn.Linear(model_spec.d_model, model_spec.z_vocab)

    def forward(self, tokens: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(tokens)  # [B,N,d]
        h = self.encoder(x, src_key_padding_mask=key_padding_mask)  # [B,N,d]
        return self.lm_head(h)  # [B,N,V]


# -------------------------
# Data loading
# -------------------------
def load_manifest(data_dir: Path) -> Dict:
    path = data_dir / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"manifest.json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split_npy(data_dir: Path, split: str, mmap: bool) -> np.ndarray:
    path = data_dir / f"{split}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{split}.npy not found: {path}")
    if mmap:
        return np.load(str(path), mmap_mode="r")
    return np.load(str(path))


def np_to_torch_u8(x: np.ndarray, copy: bool) -> torch.Tensor:
    """
    If copy=True, ensures writable backing memory and avoids PyTorch 'non-writable' warnings.
    """
    if copy:
        x = np.array(x, copy=True)
    return torch.from_numpy(x)  # uint8


# -------------------------
# MLM helpers
# -------------------------
def build_pad_mask(tokens: torch.Tensor, pad_z: int) -> torch.Tensor:
    # True = PAD (ignore in attention)
    return (tokens[..., 0] == int(pad_z))


def mlm_mask_z_only(
    tokens: torch.Tensor,
    pad_mask: torch.Tensor,
    mask_z: int,
    mask_prob: float,
    rng: Optional[torch.Generator],
    mask_mode: str,
    mask_coords: bool,
    coord_mask_value: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Z-only MLM with optional E-2 coord masking.

    Inputs:
      tokens: [B,N,4] (uint8 or long)
      pad_mask: [B,N] True=PAD
      mask_mode:
        - "all": candidates are non-PAD tokens
        - "real": candidates are non-PAD AND Z!=0 (exclude empty tokens)
      mask_coords:
        - if True: at mask positions, set coords (nx,ny,nz) = coord_mask_value (use manifest N)
      coord_mask_value:
        - integer within [0..N] (N reserved for coord-mask/PAD coords)

    Returns:
      tokens_in: masked input tokens
      labels_z : [B,N] long, -100 where ignored
    """
    device = tokens.device
    B, N, _ = tokens.shape

    candidate = ~pad_mask
    if str(mask_mode).lower() == "real":
        # Exclude empty tokens (Z==0) from masking candidates
        candidate = candidate & (tokens[..., 0] != 0)

    r = torch.rand((B, N), device=device, generator=rng)
    mask_pos = candidate & (r < float(mask_prob))

    labels_z = torch.full((B, N), -100, dtype=torch.long, device=device)
    z = tokens[..., 0].long()
    labels_z[mask_pos] = z[mask_pos]

    tokens_in = tokens.clone()

    # set Z to MASK_Z
    if tokens_in.dtype == torch.uint8:
        tokens_in[..., 0][mask_pos] = torch.tensor(int(mask_z), dtype=torch.uint8, device=device)
    else:
        tokens_in[..., 0][mask_pos] = int(mask_z)

    # E-2: also hide coordinates for masked tokens
    if mask_coords:
        cmv = int(coord_mask_value)
        if tokens_in.dtype == torch.uint8:
            tokens_in[..., 1:][mask_pos] = torch.tensor(cmv, dtype=torch.uint8, device=device)
        else:
            tokens_in[..., 1:][mask_pos] = cmv

    return tokens_in, labels_z


@torch.no_grad()
def masked_metrics(
    logits: torch.Tensor,
    labels_z: torch.Tensor,
    seen_z_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    seen_z_mask: Bool tensor [V] where V=logits.size(-1); True for Z seen in train.
    """
    pred = logits.argmax(dim=-1)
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
        # safe indexing: replace ignore positions with 0 before indexing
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


def compute_seen_z_mask(train_tokens: torch.Tensor, pad_z: int, z_vocab: int, out_device: torch.device) -> torch.Tensor:
    """
    Build bool mask [z_vocab] where True for Z present in train (non-PAD).

    Robust across:
      - train_tokens on CPU or GPU
      - output mask needed on training device (out_device)
    """
    # compute on CPU to avoid device-mismatch indexing pitfalls
    z = train_tokens[..., 0].reshape(-1).detach().to(device="cpu", dtype=torch.long)
    z = z[z != int(pad_z)]
    uniq = torch.unique(z)
    seen = torch.zeros((int(z_vocab),), dtype=torch.bool, device="cpu")
    uniq = uniq[(uniq >= 0) & (uniq < int(z_vocab))]
    seen[uniq] = True
    return seen.to(out_device)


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
    batch_size: int,
    device: torch.device,
    amp_autocast,
    amp_enabled: bool,
    rng: Optional[torch.Generator],
    seen_z_mask: Optional[torch.Tensor],
    mask_mode: str,
    mask_coords: bool,
    coord_mask_value: int,
) -> Dict[str, float]:
    model.eval()
    n = int(val_tokens.shape[0])

    losses = []
    mets = []

    for i in range(0, n, batch_size):
        batch = val_tokens[i : i + batch_size]
        if batch.device != device:
            batch = to_device_once(batch, device)

        pad_mask = build_pad_mask(batch, pad_z=pad_z)
        tokens_in, labels_z = mlm_mask_z_only(
            tokens=batch,
            pad_mask=pad_mask,
            mask_z=mask_z,
            mask_prob=mask_prob,
            rng=rng,
            mask_mode=mask_mode,
            mask_coords=mask_coords,
            coord_mask_value=coord_mask_value,
        )

        with amp_autocast(bool(amp_enabled and device.type == "cuda")):
            logits = model(tokens_in, key_padding_mask=pad_mask)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels_z.reshape(-1),
                ignore_index=-100,
            )

        losses.append(float(loss.item()))
        mets.append(masked_metrics(logits, labels_z, seen_z_mask=seen_z_mask))

    out = {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_masked_acc": float(np.mean([m["masked_acc"] for m in mets])) if mets else 0.0,
        "val_masked_acc_real": float(np.mean([m["masked_acc_real"] for m in mets])) if mets else 0.0,
        "val_masked_acc_empty": float(np.mean([m["masked_acc_empty"] for m in mets])) if mets else 0.0,
        "val_masked_acc_seenZ": float(np.mean([m["masked_acc_seenZ"] for m in mets])) if mets else 0.0,
        "val_masked_acc_unseenZ": float(np.mean([m["masked_acc_unseenZ"] for m in mets])) if mets else 0.0,
        "val_n_mask": float(np.mean([m["n_mask"] for m in mets])) if mets else 0.0,
        "val_n_mask_real": float(np.mean([m["n_mask_real"] for m in mets])) if mets else 0.0,
        "val_n_mask_empty": float(np.mean([m["n_mask_empty"] for m in mets])) if mets else 0.0,
        "val_n_mask_seenZ": float(np.mean([m["n_mask_seenZ"] for m in mets])) if mets else 0.0,
        "val_n_mask_unseenZ": float(np.mean([m["n_mask_unseenZ"] for m in mets])) if mets else 0.0,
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

    # E-2
    p.add_argument(
        "--mask-coords",
        action="store_true",
        help="E-2: also hide (nx,ny,nz) for masked tokens by setting them to coord_mask_value (= manifest N).",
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
    # keep your existing behavior: default out-dir is runs/apt_mlm, exp_dir becomes runs/apt_mlm/<exp_name>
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

    # E-2: coordinate mask value fixed from manifest N
    COORD_MASK_VALUE = N

    print("=== APT MLM (experiment-ready, Step B metrics + E-2 coord masking) ===")
    print(f"exp_dir={exp_dir}")
    print(f"device={device.type}  preload_device={args.preload_device}  N={N}  NMAX={NMAX}")
    print(
        f"PAD_Z={PAD_Z} MASK_Z={MASK_Z} mask_prob={args.mask_prob} mask_mode={args.mask_mode} "
        f"mask_coords={bool(args.mask_coords)} coord_mask_value={COORD_MASK_VALUE}"
    )

    # To avoid PyTorch 'non-writable tensor' warnings in preload-device=none,
    # we load without mmap in that mode (dataset is small enough: uint8).
    use_mmap = (args.preload_device != "none")

    train_np = load_split_npy(data_dir, "train", mmap=use_mmap)
    val_np = load_split_npy(data_dir, "val", mmap=use_mmap)

    if args.max_train_samples and args.max_train_samples > 0:
        train_np = train_np[: int(args.max_train_samples)]
    if args.max_val_samples and args.max_val_samples > 0:
        val_np = val_np[: int(args.max_val_samples)]

    if args.overfit_n and args.overfit_n > 0:
        n = int(args.overfit_n)
        train_np = train_np[:n]
        val_np = val_np[:n]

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
    seen_z_mask = compute_seen_z_mask(train_all, pad_z=PAD_Z, z_vocab=model_spec.z_vocab, out_device=device)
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
        }
        save_checkpoint(exp_dir / "best.ckpt", state)

    def record_common() -> Dict[str, object]:
        # explicitly store mask settings in every metrics record (requested)
        return {
            "mask_prob": float(args.mask_prob),
            "mask_mode": str(args.mask_mode),
            "mask_coords": bool(args.mask_coords),
            "coord_mask_value": int(COORD_MASK_VALUE),
        }

    try:
        for epoch_i in range(start_epoch, int(args.epochs)):
            model.train()

            if train_all.device.type == "cuda":
                idx = torch.randperm(train_n, device=device, generator=gen)
            else:
                idx = torch.randperm(train_n, device="cpu")

            for b in range(0, train_n, int(args.batch_size)):
                batch_idx = idx[b : b + int(args.batch_size)]
                batch = train_all[batch_idx]
                if batch.device != device:
                    batch = to_device_once(batch, device)

                pad_mask = build_pad_mask(batch, pad_z=PAD_Z)
                tokens_in, labels_z = mlm_mask_z_only(
                    tokens=batch,
                    pad_mask=pad_mask,
                    mask_z=MASK_Z,
                    mask_prob=float(args.mask_prob),
                    rng=gen,
                    mask_mode=str(args.mask_mode),
                    mask_coords=bool(args.mask_coords),
                    coord_mask_value=int(COORD_MASK_VALUE),
                )

                opt.zero_grad(set_to_none=True)

                with amp_autocast(bool(args.amp and device.type == "cuda")):
                    logits = model(tokens_in, key_padding_mask=pad_mask)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        labels_z.reshape(-1),
                        ignore_index=-100,
                    )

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
                    m = masked_metrics(logits, labels_z, seen_z_mask=seen_z_mask)
                    rec = {
                        "time": time.time(),
                        "epoch": int(epoch_i),
                        "step": int(step),
                        "split": "train",
                        "loss": float(loss.item()),
                        "lr": float(opt.param_groups[0]["lr"]),
                        **record_common(),
                        **m,
                    }
                    print(
                        f"epoch={epoch_i} step={step:6d} loss={rec['loss']:.4f} "
                        f"acc={rec['masked_acc']:.4f} real={rec['masked_acc_real']:.4f} empty={rec['masked_acc_empty']:.4f} "
                        f"seen={rec['masked_acc_seenZ']:.4f} unseen={rec['masked_acc_unseenZ']:.4f}"
                    )
                    append_jsonl(metrics_path, rec)

                if int(args.eval_every) > 0 and step > 0 and (step % int(args.eval_every) == 0):
                    ev = run_eval(
                        model=model,
                        val_tokens=val_all,
                        pad_z=PAD_Z,
                        mask_z=MASK_Z,
                        mask_prob=float(args.mask_prob),
                        batch_size=int(args.batch_size),
                        device=device,
                        amp_autocast=amp_autocast,
                        amp_enabled=bool(args.amp),
                        rng=gen,
                        seen_z_mask=seen_z_mask,
                        mask_mode=str(args.mask_mode),
                        mask_coords=bool(args.mask_coords),
                        coord_mask_value=int(COORD_MASK_VALUE),
                    )
                    rec = {
                        "time": time.time(),
                        "epoch": int(epoch_i),
                        "step": int(step),
                        "split": "val",
                        **record_common(),
                        **ev,
                    }
                    print(
                        f"[eval] step={step:6d} val_loss={ev['val_loss']:.4f} "
                        f"acc={ev['val_masked_acc']:.4f} real={ev['val_masked_acc_real']:.4f} empty={ev['val_masked_acc_empty']:.4f} "
                        f"seen={ev['val_masked_acc_seenZ']:.4f} unseen={ev['val_masked_acc_unseenZ']:.4f}"
                    )
                    append_jsonl(metrics_path, rec)

                    if ev["val_loss"] < best_val_loss:
                        best_val_loss = float(ev["val_loss"])
                        save_best(best_val_loss, epoch_i)

                if int(args.save_every) > 0 and step > 0 and (step % int(args.save_every) == 0):
                    save_last(epoch_i)

                step += 1

            save_last(epoch_i)

    except KeyboardInterrupt:
        print("\n[interrupt] KeyboardInterrupt caught. Saving last.ckpt and exiting.")
        save_last(epoch_i if "epoch_i" in locals() else start_epoch)
        print("done.")
        return

    # final eval (and update best here too)
    ev = run_eval(
        model=model,
        val_tokens=val_all,
        pad_z=PAD_Z,
        mask_z=MASK_Z,
        mask_prob=float(args.mask_prob),
        batch_size=int(args.batch_size),
        device=device,
        amp_autocast=amp_autocast,
        amp_enabled=bool(args.amp),
        rng=gen,
        seen_z_mask=seen_z_mask,
        mask_mode=str(args.mask_mode),
        mask_coords=bool(args.mask_coords),
        coord_mask_value=int(COORD_MASK_VALUE),
    )

    if ev["val_loss"] < best_val_loss:
        best_val_loss = float(ev["val_loss"])
        save_best(best_val_loss, int(args.epochs))

    rec = {
        "time": time.time(),
        "epoch": int(args.epochs),
        "step": int(step),
        "split": "val_final",
        **record_common(),
        **ev,
        "best_val_loss": float(best_val_loss),
    }
    print(
        f"[final eval] val_loss={ev['val_loss']:.4f} "
        f"acc={ev['val_masked_acc']:.4f} real={ev['val_masked_acc_real']:.4f} empty={ev['val_masked_acc_empty']:.4f} "
        f"seen={ev['val_masked_acc_seenZ']:.4f} unseen={ev['val_masked_acc_unseenZ']:.4f} "
        f"best_val_loss={best_val_loss:.4f}"
    )
    append_jsonl(metrics_path, rec)

    save_last(int(args.epochs))
    print("done.")


if __name__ == "__main__":
    main()
