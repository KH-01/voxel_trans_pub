#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


def load_manifest(data_dir: Path) -> Optional[Dict[str, Any]]:
    p = data_dir / "manifest.json"
    if p.exists():
        return json.load(open(p, "r", encoding="utf-8"))
    return None


def infer_spec_from_data(
    data_dir: Path,
    pad_z: int = 120,
    mask_z: int = 121,
    sample_structures: int = 256,
) -> Tuple[int, int, int]:
    """
    Infer (N, PAD_Z, MASK_Z) from existing .npy without manifest.
    N is inferred as max of coordinates among a small slice.
    """
    for split in ["train", "val", "test"]:
        npy = data_dir / f"{split}.npy"
        if not npy.exists():
            continue
        x = np.load(npy, mmap_mode="r")  # [S, NMAX, 4] uint8
        if x.ndim != 3 or x.shape[2] != 4:
            raise ValueError(f"Unexpected shape in {npy}: {x.shape}")

        s = min(int(sample_structures), int(x.shape[0]))
        xs = x[:s]  # small slice

        coords = xs[:, :, 1:]  # [s, NMAX, 3]
        # N should appear as PAD coordinate value; so coords.max() == N typically.
        N = int(coords.max())
        return N, int(pad_z), int(mask_z)

    raise FileNotFoundError(f"No split .npy found under: {data_dir}")


def unique_z_nonpad(x: np.ndarray, pad_z: int) -> np.ndarray:
    z = x[:, :, 0].reshape(-1)
    nonpad = z != pad_z
    z2 = z[nonpad]
    if z2.size == 0:
        return np.array([], dtype=np.int64)
    return np.unique(z2.astype(np.int64))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--pad-z", type=int, default=120)
    ap.add_argument("--mask-z", type=int, default=121)
    ap.add_argument("--infer-without-manifest", action="store_true", default=True)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)

    mf = load_manifest(data_dir)
    if mf is not None:
        N = int(mf["spec"]["N"])
        pad_z = int(mf["spec"]["special_tokens"]["PAD"][0])
        mask_z = int(mf["spec"]["special_tokens"]["MASK"][0])
        manifest_path = str(data_dir / "manifest.json")
        inferred = False
    else:
        if not args.infer_without_manifest:
            raise FileNotFoundError(f"manifest.json not found: {data_dir/'manifest.json'}")
        N, pad_z, mask_z = infer_spec_from_data(
            data_dir,
            pad_z=int(args.pad_z),
            mask_z=int(args.mask_z),
        )
        manifest_path = "(missing) -> inferred from npy"
        inferred = True

    print("=== APT split audit ===")
    print("data_dir:", data_dir)
    print("manifest:", manifest_path)
    print("N:", N, "PAD_Z:", pad_z, "MASK_Z:", mask_z)
    if inferred:
        print("NOTE: manifest.json was missing; spec was inferred from .npy slice.")

    z_sets: Dict[str, set] = {}
    for split in ["train", "val", "test"]:
        p = data_dir / f"{split}.npy"
        if not p.exists():
            print(f"{split}: missing {p.name}")
            z_sets[split] = set()
            continue
        x = np.load(p, mmap_mode="r")
        uniq = unique_z_nonpad(x, pad_z=pad_z)
        z_sets[split] = set(uniq.tolist())
        print(f"{split}: unique Z (non-PAD) = {len(uniq)}")
        print("  sorted:", sorted(uniq.tolist()))

    train_set = z_sets.get("train", set())
    for split in ["val", "test"]:
        s = z_sets.get(split, set())
        ood = sorted(list(s - train_set))
        print()
        print(f"{split} OOD Z ({split} - train): {len(ood)}")
        if ood:
            print("  ", ood)

    print()
    print("Note:")
    print("- If val/test contain many Z unseen in train, MLM accuracy will be low by design.")
    print("- For pure pipeline sanity, you can temporarily use file-level split (leakage OK).")
    print("- For true generalization, ensure element coverage in train or use stratified group split.")


if __name__ == "__main__":
    main()
