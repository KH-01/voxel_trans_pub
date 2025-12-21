#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# --- src-layout bootstrap ---
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if _SRC_DIR.exists():
    sys.path.insert(0, str(_SRC_DIR))
# ---------------------------

import numpy as np
import torch
from torch.utils.data import DataLoader

from mivox.data.apt_dataset import APTSequenceDataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True, help="directory containing train.npy/manifest.json")
    p.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--pad-z", type=int, default=120)
    p.add_argument("--empty-z", type=int, default=0)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found: {manifest_path}")

    manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
    N = int(manifest["spec"]["N"])
    nmax = int(manifest["spec"]["nmax"])

    npy_path = data_dir / f"{args.split}.npy"
    ds = APTSequenceDataset(npy_path, mmap=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)

    batch = next(iter(dl))  # [B,NMAX,4] uint8
    assert batch.ndim == 3 and batch.shape[2] == 4

    Z = batch[:, :, 0]
    coords = batch[:, :, 1:]

    pad_mask = (Z == args.pad_z)
    nonpad_mask = ~pad_mask

    # coordinate checks
    coord_ok_nonpad = True
    if nonpad_mask.any():
        coord_ok_nonpad = bool(((coords[nonpad_mask] >= 0) & (coords[nonpad_mask] < N)).all().item())
    coord_ok_pad = True
    if pad_mask.any():
        coord_ok_pad = bool((coords[pad_mask] == N).all().item())

    # ratios
    nonpad_count = int(nonpad_mask.sum().item())
    empty_count = int(((Z == args.empty_z) & nonpad_mask).sum().item())
    empty_ratio = float(empty_count / max(1, nonpad_count))

    nonpad_per_sample = nonpad_mask.sum(dim=1).cpu().numpy()
    print("=== quicklook APT batch ===")
    print(f"split: {args.split}")
    print(f"manifest N={N}, nmax={nmax}")
    print(f"batch: {tuple(batch.shape)}, dtype={batch.dtype}")
    print(f"PAD coord == N: {coord_ok_pad}")
    print(f"non-PAD coords in [0..N-1]: {coord_ok_nonpad}")
    print(f"nonPAD tokens/sample: mean={nonpad_per_sample.mean():.2f}, min={nonpad_per_sample.min()}, max={nonpad_per_sample.max()}")
    print(f"empty_ratio among nonPAD tokens: {empty_ratio:.4f}")


if __name__ == "__main__":
    main()
