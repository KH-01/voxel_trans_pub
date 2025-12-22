#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

# --- src-layout bootstrap ---
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if _SRC_DIR.exists():
    sys.path.insert(0, str(_SRC_DIR))
# ---------------------------

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mivox.models.apt_input import APTVocabSpec, CrystalInputLayer


def seed_all(seed: int) -> None:
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class MLMConfig:
    mask_prob: float = 0.15
    ignore_index: int = -100


def make_mlm_batch_z_only(
    batch_tokens: torch.Tensor,  # [B,N,4] int32 on device (recommended)
    pad_z: int,
    mask_z: int,
    cfg: MLMConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Z-only masking:
      - coords are unchanged
      - Z is replaced with MASK_Z at masked positions
      - labels_z has original Z at masked positions; else ignore_index
    """
    # batch_tokens dtype: int32/int64 recommended
    tokens_in = batch_tokens.clone()
    Z = batch_tokens[..., 0]

    pad_mask = Z.eq(int(pad_z))
    mask_pos = (~pad_mask) & (torch.rand_like(Z.float()) < float(cfg.mask_prob))

    labels_z = torch.full(Z.shape, int(cfg.ignore_index), dtype=torch.long, device=Z.device)
    labels_z[mask_pos] = Z[mask_pos].to(torch.long)

    tokens_in[..., 0][mask_pos] = int(mask_z)
    return tokens_in, labels_z


class APTMLMModel(nn.Module):
    def __init__(
        self,
        grid_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_ff: int,
        dropout: float,
        z_vocab_size: int,
        vocab: APTVocabSpec,
        strict_input_checks: bool = False,
    ) -> None:
        super().__init__()
        self.vocab = vocab

        self.input_layer = CrystalInputLayer(
            grid_size=grid_size,
            d_model=d_model,
            z_vocab_size=z_vocab_size,
            vocab=vocab,
            strict=strict_input_checks,
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head_z = nn.Linear(d_model, z_vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(tokens)  # [B,N,d]
        pad_mask = self.input_layer.make_pad_mask(tokens)  # [B,N] True ignore
        h = self.encoder(x, src_key_padding_mask=pad_mask)  # [B,N,d]
        return self.head_z(h)  # [B,N,V]


def masked_accuracy(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> float:
    with torch.no_grad():
        pred = logits.argmax(dim=-1)
        mask = labels.ne(int(ignore_index))
        if mask.sum().item() == 0:
            return 0.0
        return float((pred[mask] == labels[mask]).float().mean().item())


def load_all_tokens_to_device(
    npy_path: Path,
    device: torch.device,
    dtype_on_device: torch.dtype = torch.int32,
    pin_memory: bool = True,
) -> torch.Tensor:
    """
    Loads .npy once, creates a contiguous CPU copy (writable), converts dtype, then moves once to device.
    """
    arr = np.load(str(npy_path), mmap_mode="r")  # memmap view
    arr = np.array(arr, copy=True)               # contiguous RAM copy (writable)
    t = torch.from_numpy(arr)                    # uint8 on CPU
    t = t.to(dtype_on_device)                    # int32 on CPU (recommended)

    if device.type == "cuda":
        if pin_memory:
            t = t.pin_memory()
        t = t.to(device, non_blocking=True)      # ONE-TIME transfer
    else:
        t = t.to(device)
    return t


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)

    # model
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--dim-ff", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--z-vocab-size", type=int, default=256)

    # mlm
    p.add_argument("--mask-prob", type=float, default=0.15)
    p.add_argument("--eval-every", type=int, default=200)  # steps
    p.add_argument("--log-every", type=int, default=50)    # steps

    # speed options
    p.add_argument("--amp", action="store_true", help="use mixed precision on CUDA for speed (slight numeric differences)")
    p.add_argument("--compile", action="store_true", help="use torch.compile if available (PyTorch 2.x)")
    p.add_argument("--pin-memory", action="store_true", help="pin CPU memory for the one-time H2D transfer")
    p.add_argument("--overfit-n", type=int, default=0, help="if >0, only use first N train samples (debug/overfit)")

    args = p.parse_args()
    seed_all(args.seed)

    data_dir = Path(args.data_dir)
    manifest = json.load(open(data_dir / "manifest.json", "r", encoding="utf-8"))
    N = int(manifest["spec"]["N"])
    nmax = int(manifest["spec"]["nmax"])
    assert nmax == 550, f"expected NMAX=550, got {nmax}"

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    vocab = APTVocabSpec(pad_z=120, mask_z=121, empty_z=0)
    cfg = MLMConfig(mask_prob=float(args.mask_prob), ignore_index=-100)

    print("=== preload APT MLM (no repeated transfers) ===")
    print(f"device={device}  N={N}  NMAX={nmax}")
    print("Loading full train/val arrays...")

    train_all = load_all_tokens_to_device(
        data_dir / "train.npy",
        device=device,
        dtype_on_device=torch.int32,
        pin_memory=bool(args.pin_memory),
    )
    val_all = load_all_tokens_to_device(
        data_dir / "val.npy",
        device=device,
        dtype_on_device=torch.int32,
        pin_memory=bool(args.pin_memory),
    )

    if args.overfit_n and args.overfit_n > 0:
        train_all = train_all[: int(args.overfit_n)]
        val_all = val_all[: min(int(args.overfit_n), val_all.shape[0])]

    n_train = int(train_all.shape[0])
    n_val = int(val_all.shape[0])
    print(f"train_all: {tuple(train_all.shape)} dtype={train_all.dtype}")
    print(f"val_all  : {tuple(val_all.shape)} dtype={val_all.dtype}")

    model = APTMLMModel(
        grid_size=N,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_ff=args.dim_ff,
        dropout=args.dropout,
        z_vocab_size=args.z_vocab_size,
        vocab=vocab,
        strict_input_checks=False,
    ).to(device)

    if args.compile:
        try:
            model = torch.compile(model)  # PyTorch 2.x
            print("torch.compile: enabled")
        except Exception as e:
            print(f"torch.compile: failed ({e}); continuing without compile")

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    def eval_once(max_batches: int = 20) -> Tuple[float, float]:
        model.eval()
        losses = []
        accs = []
        B = int(args.batch_size)
        steps = 0

        with torch.no_grad():
            # sequential batches (no transfer)
            for i in range(0, n_val, B):
                batch = val_all[i : i + B]
                if batch.shape[0] < 2:
                    continue
                tokens_in, labels_z = make_mlm_batch_z_only(batch, vocab.pad_z, vocab.mask_z, cfg)

                with torch.cuda.amp.autocast(enabled=(args.amp and device.type == "cuda")):
                    logits = model(tokens_in)
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        labels_z.view(-1),
                        ignore_index=cfg.ignore_index,
                    )

                losses.append(float(loss.item()))
                accs.append(masked_accuracy(logits, labels_z, ignore_index=cfg.ignore_index))

                steps += 1
                if steps >= max_batches:
                    break

        model.train()
        return float(np.mean(losses)), float(np.mean(accs))

    # training
    model.train()
    B = int(args.batch_size)
    global_step = 0

    for epoch in range(int(args.epochs)):
        # shuffle indices ON DEVICE (no CPU involvement)
        perm = torch.randperm(n_train, device=device)

        for s in range(0, n_train, B):
            idx = perm[s : s + B]
            if idx.numel() < 2:
                continue

            batch = train_all.index_select(0, idx)  # [B,N,4] on device (no transfer)

            tokens_in, labels_z = make_mlm_batch_z_only(batch, vocab.pad_z, vocab.mask_z, cfg)

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(args.amp and device.type == "cuda")):
                logits = model(tokens_in)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels_z.view(-1),
                    ignore_index=cfg.ignore_index,
                )

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            if global_step % int(args.log_every) == 0:
                acc = masked_accuracy(logits, labels_z, ignore_index=cfg.ignore_index)
                print(f"epoch={epoch} step={global_step:6d} loss={loss.item():.4f} masked_acc={acc:.4f}")

            if global_step > 0 and global_step % int(args.eval_every) == 0:
                vloss, vacc = eval_once()
                print(f"[eval] step={global_step:6d} val_loss={vloss:.4f} val_masked_acc={vacc:.4f}")

            global_step += 1

    vloss, vacc = eval_once()
    print(f"[final eval] val_loss={vloss:.4f} val_masked_acc={vacc:.4f}")
    print("done.")


if __name__ == "__main__":
    main()
