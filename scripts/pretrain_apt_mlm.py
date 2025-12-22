#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
APT MLM pretraining (experiment-ready, operational minimum).

Guarantees:
- One command:
  (1) train -> (2) checkpoint save -> (3) val eval -> (4) resume
- Experiment directory:
  runs/apt_mlm/<timestamp_or_expname>/
    - config.json
    - metrics.jsonl
    - last.ckpt
    - best.ckpt (by val_loss)

Data:
- tokens: uint8 [S, NMAX, 4], token=(Z,nx,ny,nz)
- PAD_Z=120, MASK_Z=121, PAD coords=(N,N,N)

MLM:
- z-only masking (coords kept)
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
    # Prefer repo helper if present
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

    # New API: torch.amp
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

    # Old API: torch.cuda.amp
    from torch.cuda.amp import autocast as _autocast  # type: ignore
    from torch.cuda.amp import GradScaler as _GradScaler  # type: ignore

    def autocast_ctx(enabled_flag: bool):
        return _autocast(enabled=bool(enabled_flag))

    scaler = _GradScaler(enabled=enabled)
    return autocast_ctx, scaler


# -------------------------
# Minimal model blocks (self-contained)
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
        if tokens.dtype != torch.long:
            tok = tokens.long()
        else:
            tok = tokens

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


def load_split_npy(data_dir: Path, split: str) -> np.ndarray:
    path = data_dir / f"{split}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{split}.npy not found: {path}")
    return np.load(str(path), mmap_mode="r")  # memmap uint8


def np_to_torch_u8(x: np.ndarray, copy: bool) -> torch.Tensor:
    # memmap is non-writable; copy allows pin_memory and avoids warnings.
    if copy:
        x = np.array(x, copy=True)
    return torch.from_numpy(x)  # uint8


# -------------------------
# MLM helpers
# -------------------------
def build_pad_mask(tokens: torch.Tensor, pad_z: int) -> torch.Tensor:
    # True = ignore
    return (tokens[..., 0] == int(pad_z))


def mlm_mask_z_only(
    tokens: torch.Tensor,
    pad_mask: torch.Tensor,
    mask_z: int,
    mask_prob: float,
    rng: Optional[torch.Generator],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Input:
      tokens: [B,N,4]
      pad_mask: [B,N] True=PAD
    Output:
      tokens_in: [B,N,4] (Z replaced by MASK at mask positions)
      labels_z:  [B,N] long, -100 for ignore
    """
    device = tokens.device
    B, N, _ = tokens.shape

    candidate = ~pad_mask
    r = torch.rand((B, N), device=device, generator=rng)
    mask_pos = candidate & (r < float(mask_prob))

    labels_z = torch.full((B, N), -100, dtype=torch.long, device=device)
    z = tokens[..., 0].long()
    labels_z[mask_pos] = z[mask_pos]

    tokens_in = tokens.clone()
    if tokens_in.dtype == torch.uint8:
        tokens_in[..., 0][mask_pos] = torch.tensor(int(mask_z), dtype=torch.uint8, device=device)
    else:
        tokens_in[..., 0][mask_pos] = int(mask_z)

    return tokens_in, labels_z


@torch.no_grad()
def masked_accuracy(logits: torch.Tensor, labels_z: torch.Tensor) -> float:
    pred = logits.argmax(dim=-1)
    m = (labels_z != -100)
    if m.sum().item() == 0:
        return 0.0
    return float((pred[m] == labels_z[m]).float().mean().item())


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
) -> Tuple[float, float]:
    model.eval()
    n = val_tokens.shape[0]
    losses = []
    accs = []

    for i in range(0, n, batch_size):
        batch = val_tokens[i : i + batch_size]
        if batch.device != device:
            batch = to_device_once(batch, device)

        pad_mask = build_pad_mask(batch, pad_z=pad_z)
        tokens_in, labels_z = mlm_mask_z_only(batch, pad_mask, mask_z=mask_z, mask_prob=mask_prob, rng=rng)

        with amp_autocast(bool(amp_enabled and device.type == "cuda")):
            logits = model(tokens_in, key_padding_mask=pad_mask)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels_z.reshape(-1),
                ignore_index=-100,
            )

        losses.append(float(loss.item()))
        accs.append(masked_accuracy(logits, labels_z))

    model.train()
    return float(np.mean(losses)), float(np.mean(accs))


# -------------------------
# main
# -------------------------
def main() -> None:
    p = argparse.ArgumentParser()

    # data / io
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="runs/apt_mlm")
    p.add_argument("--exp-name", type=str, default="", help="default: timestamp")

    # device / perf
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--preload-device", choices=["none", "cpu", "gpu"], default="gpu")
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--tf32", action="store_true")

    # training
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=200)

    # ckpt
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--resume", type=str, default="", help="ckpt path or exp dir")

    # MLM
    p.add_argument("--mask-prob", type=float, default=0.15)

    # subset / debug
    p.add_argument("--overfit-n", type=int, default=0)
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--max-val-samples", type=int, default=0)

    # model hyperparams
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--dim-feedforward", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--norm-first", action="store_true")

    p.add_argument("--seed", type=int, default=0)

    args = p.parse_args()

    # ---- define exp_name FIRST (fixes your NameError) ----
    exp_name = args.exp_name.strip() or now_compact()

    base_out = Path(args.out_dir)
    # avoid "runs/apt_mlm/apt_mlm/..."
    if base_out.name == "apt_mlm":
        exp_dir = base_out / exp_name
    else:
        exp_dir = base_out / "apt_mlm" / exp_name
    mkdir(exp_dir)

    # save config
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

    print("=== APT MLM (experiment-ready) ===")
    print(f"exp_dir={exp_dir}")
    print(f"device={device.type}  preload_device={args.preload_device}  N={N}  NMAX={NMAX}")
    print(f"PAD_Z={PAD_Z} MASK_Z={MASK_Z} mask_prob={args.mask_prob}")

    # load npy (memmap)
    train_np = load_split_npy(data_dir, "train")
    val_np = load_split_npy(data_dir, "val")

    # caps
    if args.max_train_samples and args.max_train_samples > 0:
        train_np = train_np[: int(args.max_train_samples)]
    if args.max_val_samples and args.max_val_samples > 0:
        val_np = val_np[: int(args.max_val_samples)]

    # overfit
    if args.overfit_n and args.overfit_n > 0:
        n = int(args.overfit_n)
        train_np = train_np[:n]
        val_np = val_np[:n]

    # convert torch
    copy_for_torch = args.preload_device in ("cpu", "gpu")
    train_all = np_to_torch_u8(train_np, copy=copy_for_torch)
    val_all = np_to_torch_u8(val_np, copy=copy_for_torch)

    # preload
    if args.preload_device == "cpu":
        if args.pin_memory:
            train_all = train_all.pin_memory()
            val_all = val_all.pin_memory()
    elif args.preload_device == "gpu":
        if device.type != "cuda":
            raise RuntimeError("--preload-device gpu requires --device cuda")
        train_all = to_device_once(train_all, device)
        val_all = to_device_once(val_all, device)
    else:
        # none: keep CPU (and usually memmap-backed); avoid mutating base tensor
        pass

    print(f"train_all: {tuple(train_all.shape)} dtype={train_all.dtype} device={train_all.device}")
    print(f"val_all  : {tuple(val_all.shape)} dtype={val_all.dtype} device={val_all.device}")

    # model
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

    # resume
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
        # restore RNG if present
        if "torch_rng_state" in ck:
            try:
                torch.random.set_rng_state(ck["torch_rng_state"])
            except Exception:
                pass
        if device.type == "cuda" and "cuda_rng_state_all" in ck and ck["cuda_rng_state_all"] is not None:
            try:
                torch.cuda.random.set_rng_state_all(ck["cuda_rng_state_all"])
            except Exception:
                pass
        print(f"[resume] loaded {ckpt_path} step={step} epoch={start_epoch} best_val_loss={best_val_loss:.6f}")

    metrics_path = exp_dir / "metrics.jsonl"
    if step == 0 and metrics_path.exists():
        backup = exp_dir / f"metrics.jsonl.bak_{now_compact()}"
        os.replace(metrics_path, backup)

    # mask RNG generator
    gen = torch.Generator(device=device)
    gen.manual_seed(int(args.seed) + 999)

    train_n = int(train_all.shape[0])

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
            "torch_rng_state": torch.random.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.random.get_rng_state_all() if device.type == "cuda" else None,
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

    for epoch_i in range(start_epoch, int(args.epochs)):
        model.train()

        # shuffle indices each epoch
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
                batch, pad_mask, mask_z=MASK_Z, mask_prob=float(args.mask_prob), rng=gen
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
                acc = masked_accuracy(logits, labels_z)
                rec = {
                    "time": time.time(),
                    "epoch": int(epoch_i),
                    "step": int(step),
                    "split": "train",
                    "loss": float(loss.item()),
                    "masked_acc": float(acc),
                    "lr": float(opt.param_groups[0]["lr"]),
                }
                print(f"epoch={epoch_i} step={step:6d} loss={rec['loss']:.4f} masked_acc={rec['masked_acc']:.4f}")
                append_jsonl(metrics_path, rec)

            if int(args.eval_every) > 0 and step > 0 and (step % int(args.eval_every) == 0):
                val_loss, val_acc = run_eval(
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
                )
                rec = {
                    "time": time.time(),
                    "epoch": int(epoch_i),
                    "step": int(step),
                    "split": "val",
                    "val_loss": float(val_loss),
                    "val_masked_acc": float(val_acc),
                }
                print(f"[eval] step={step:6d} val_loss={val_loss:.4f} val_masked_acc={val_acc:.4f}")
                append_jsonl(metrics_path, rec)

                if val_loss < best_val_loss:
                    best_val_loss = float(val_loss)
                    save_best(best_val_loss, epoch_i)

            if int(args.save_every) > 0 and step > 0 and (step % int(args.save_every) == 0):
                save_last(epoch_i)

            step += 1

        # end epoch save
        save_last(epoch_i)

    # final eval
    val_loss, val_acc = run_eval(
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
    )
    rec = {
        "time": time.time(),
        "epoch": int(args.epochs),
        "step": int(step),
        "split": "val_final",
        "val_loss": float(val_loss),
        "val_masked_acc": float(val_acc),
        "best_val_loss": float(best_val_loss),
    }
    print(f"[final eval] val_loss={val_loss:.4f} val_masked_acc={val_acc:.4f} best_val_loss={best_val_loss:.4f}")
    append_jsonl(metrics_path, rec)

    save_last(int(args.epochs))
    print("done.")


if __name__ == "__main__":
    main()
