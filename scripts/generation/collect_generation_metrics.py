#!/usr/bin/env python3
# scripts/generation/collect_generation_metrics.py
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def load_tokens_npy(path: str) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3:
        # [B, L, 4] -> assume B=1
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Unexpected tokens shape: {arr.shape} for {path}")
    return arr


def summarize_tokens(tokens: np.ndarray, pad_z: int, empty_z: int) -> Tuple[int, int, Dict[int, int]]:
    z = tokens[:, 0].astype(int)

    valid_mask = (z != pad_z)
    atom_mask = valid_mask & (z != empty_z)

    n_valid = int(valid_mask.sum())
    n_atoms = int(atom_mask.sum())

    comp: Dict[int, int] = {}
    for zi in z[atom_mask]:
        comp[int(zi)] = comp.get(int(zi), 0) + 1

    return n_valid, n_atoms, comp


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect generation metrics from *.npy tokens.")
    ap.add_argument("--glob", dest="pattern", default="artifacts/gen/sweep/**/go_gen.npy")
    ap.add_argument("--out", default="artifacts/gen/metrics_generation.jsonl")
    ap.add_argument("--pad-z", type=int, default=120)
    ap.add_argument("--empty-z", type=int, default=0)
    args = ap.parse_args()

    paths = sorted(glob.glob(args.pattern, recursive=True))
    if not paths:
        raise SystemExit(f"No files matched: {args.pattern}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for p in paths:
            tokens = load_tokens_npy(p)
            n_valid, n_atoms, comp = summarize_tokens(tokens, pad_z=args.pad_z, empty_z=args.empty_z)
            rec = {
                "path": p,
                "n_valid_slots": n_valid,
                "n_atoms": n_atoms,
                "composition": comp,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
