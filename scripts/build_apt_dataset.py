#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build APT token-sequence dataset from CIF files.

Outputs:
  out_dir/
    train.npy, val.npy, test.npy  (shape: [n_split, NMAX, 4], dtype: uint8)
    manifest.json

Key requirements implemented:
- N = int(round(L / Box))  (no hardcode)
- token = (Z, nx, ny, nz), dtype uint8
- special tokens:
    PAD  = (120, N, N, N)
    MASK = (121, N, N, N)  # not used in dataset generation; used at training time
- center-mode: random|all|oxygen (oxygen fallback defined)
- rotation: discrete (0/90/180/270 z-rot) | random (continuous z-rot)
- jitter-std optional
- PBC: best-effort supercell repeat
- crop: [-L/2, L/2)
- voxelize floor((x+L/2)/Box)
- collisions: keep atom closer to origin
- empty atoms: near-neighbor 6 directions, target ~ Nreal * empty_ratio
- NMAX: truncate by center distance, pad with PAD

Notes:
- Parallelization uses ProcessPoolExecutor.
- Uses np.lib.format.open_memmap to create .npy without loading full arrays in RAM.
"""

from __future__ import annotations

# --- make src-layout importable when running as a script ---
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if _SRC_DIR.exists():
    sys.path.insert(0, str(_SRC_DIR))
# ---------------------------------------------------------

import argparse
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from ase.io import read as ase_read

# IMPORTANT: src-layout => import mivox (not src.mivox)
from mivox.preprocess.apt_tokenizer import APTSpec, tokenize_one


# -----------------------------
# Seed helper (best-effort)
# -----------------------------
def seed_all(seed: int) -> None:
    # Prefer project utility if available, but do not depend on it.
    try:
        from mivox.utils.seed import seed_everything  # type: ignore

        seed_everything(int(seed))
        return
    except Exception:
        pass

    np.random.seed(int(seed))
    try:
        import random

        random.seed(int(seed))
    except Exception:
        pass


# -----------------------------
# Worker cache (per-process)
# -----------------------------
_ATOMS_CACHE: Dict[str, Any] = {}


def _load_atoms_cached(cif_path: str):
    # per-process cache: avoids re-reading same CIF for multiple jobs
    if cif_path in _ATOMS_CACHE:
        return _ATOMS_CACHE[cif_path].copy()
    atoms = ase_read(cif_path)
    _ATOMS_CACHE[cif_path] = atoms
    return atoms.copy()


def _worker_one(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    job keys:
      - cif_path, seed, spec_dict
    """
    cif_path = job["cif_path"]
    seed = int(job["seed"])
    spec_dict = job["spec_dict"]

    try:
        atoms = _load_atoms_cached(cif_path)
        spec = APTSpec(**spec_dict)
        arr, stats = tokenize_one(atoms, spec, seed=seed)
        return {"ok": True, "cif_path": cif_path, "arr": arr, "stats": stats}
    except Exception as e:
        return {
            "ok": False,
            "cif_path": cif_path,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(limit=5),
        }


def _parse_split(vals: List[float], n: int) -> Tuple[int, int, int]:
    if len(vals) != 3:
        raise ValueError("--split requires 3 floats: train val test")
    s = float(vals[0]) + float(vals[1]) + float(vals[2])
    if not (0.999 <= s <= 1.001):
        raise ValueError(f"--split must sum to 1.0 (got {s})")
    n_train = int(round(n * float(vals[0])))
    n_val = int(round(n * float(vals[1])))
    n_test = n - n_train - n_val
    if n_test < 0:
        # fix rounding drift
        n_test = max(0, n_test)
        n_train = n - n_val - n_test
    return n_train, n_val, n_test


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cif-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--num-samples", type=int, required=True)
    p.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1])

    p.add_argument("--box-length", type=float, default=14.5)
    p.add_argument("--voxel-size", type=float, default=0.5)
    p.add_argument("--nmax", type=int, default=550)
    p.add_argument("--empty-ratio", type=float, default=0.5)
    p.add_argument("--center-mode", type=str, choices=["random", "all", "oxygen"], default="random")
    p.add_argument("--rotation", type=str, choices=["discrete", "random"], default="discrete")
    p.add_argument("--jitter-std", type=float, default=0.0)

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)

    # robustness
    p.add_argument("--max-attempts", type=int, default=5, help="max resample attempts per sample slot")
    p.add_argument("--cif-glob", type=str, default="**/*.cif", help="glob under cif-dir")
    p.add_argument("--verbose-errors", action="store_true", help="print full tracebacks for failures")

    args = p.parse_args()
    seed_all(args.seed)

    cif_dir = Path(args.cif_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cif_files = sorted([str(p) for p in cif_dir.glob(args.cif_glob) if p.is_file()])
    if len(cif_files) == 0:
        raise FileNotFoundError(f"No CIF files found under: {cif_dir}")

    spec = APTSpec(
        box_length=float(args.box_length),
        voxel_size=float(args.voxel_size),
        nmax=int(args.nmax),
        empty_ratio=float(args.empty_ratio),
        jitter_std=float(args.jitter_std),
        rotation=str(args.rotation),
        center_mode=str(args.center_mode),
    )
    N = spec.grid_size()

    n_total = int(args.num_samples)
    n_train, n_val, n_test = _parse_split(list(args.split), n_total)

    # shuffled assignment of global samples -> split/local index
    order = np.arange(n_total, dtype=np.int64)
    rng = np.random.RandomState(int(args.seed))
    rng.shuffle(order)

    split_of = np.empty(n_total, dtype=np.int8)
    local_of = np.empty(n_total, dtype=np.int64)

    # allocate local indices per split
    counters = {"train": 0, "val": 0, "test": 0}
    # assign first n_train to train, next to val, rest to test (in shuffled global order)
    for i, g in enumerate(order.tolist()):
        if i < n_train:
            sp = "train"
        elif i < n_train + n_val:
            sp = "val"
        else:
            sp = "test"
        li = counters[sp]
        counters[sp] += 1
        split_of[g] = {"train": 0, "val": 1, "test": 2}[sp]
        local_of[g] = li

    # create .npy memmaps
    def _open_split(name: str, n_rows: int) -> np.memmap:
        path = out_dir / f"{name}.npy"
        mm = np.lib.format.open_memmap(
            filename=str(path),
            mode="w+",
            dtype=np.uint8,
            shape=(n_rows, spec.nmax, 4),
        )
        # initialize with PAD
        pad = spec.pad_token()
        mm[:] = pad[None, None, :]
        return mm

    train_mm = _open_split("train", n_train)
    val_mm = _open_split("val", n_val)
    test_mm = _open_split("test", n_test)

    split_mms = {0: train_mm, 1: val_mm, 2: test_mm}

    failures: List[Dict[str, Any]] = []
    filled = 0

    slots = list(range(n_total))
    attempts = np.zeros(n_total, dtype=np.int32)

    cif_rng = np.random.RandomState(int(args.seed) + 12345)

    cif_rng = np.random.RandomState(int(args.seed) + 12345)

    def make_job(gidx: int) -> Dict[str, Any]:
        cif_path = cif_files[int(cif_rng.randint(0, len(cif_files)))]

     # RandomState seed must be 0..2**32-1. Fold deterministically into uint32.
        sample_seed64 = (
            np.uint64(int(args.seed))
            + np.uint64(1000003) * np.uint64(int(gidx))
            + np.uint64(17) * np.uint64(int(attempts[gidx]))
        )
        sample_seed = int(np.uint32(sample_seed64))

        return {"cif_path": cif_path, "seed": sample_seed, "spec_dict": asdict(spec)}

    max_inflight = max(4, int(args.workers) * 4)

    pbar = tqdm(total=n_total, desc="build_apt_dataset", unit="sample")

    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        inflight: Dict[Any, int] = {}

        def submit_more():
            nonlocal slots
            while slots and len(inflight) < max_inflight:
                gidx = slots.pop()
                fut = ex.submit(_worker_one, make_job(gidx))
                inflight[fut] = gidx

        submit_more()

        while inflight:
            for fut in as_completed(list(inflight.keys()), timeout=None):
                gidx = inflight.pop(fut)
                res = fut.result()

                if res.get("ok", False):
                    sp = int(split_of[gidx])
                    li = int(local_of[gidx])
                    split_mms[sp][li] = res["arr"]
                    filled += 1
                    pbar.update(1)
                else:
                    attempts[gidx] += 1
                    err = {
                        "global_index": int(gidx),
                        "attempt": int(attempts[gidx]),
                        "cif_path": res.get("cif_path"),
                        "error": res.get("error"),
                    }
                    if args.verbose_errors:
                        err["traceback"] = res.get("traceback")
                    if attempts[gidx] < int(args.max_attempts):
                        slots.append(gidx)
                    else:
                        failures.append(err)
                        pbar.update(1)

                submit_more()
                break

    pbar.close()

    train_mm.flush()
    val_mm.flush()
    test_mm.flush()

    manifest = {
        "cif_dir": str(cif_dir),
        "cif_glob": args.cif_glob,
        "num_cifs_found": int(len(cif_files)),
        "num_samples_requested": int(n_total),
        "split": {"train": int(n_train), "val": int(n_val), "test": int(n_test)},
        "spec": {
            "box_length": float(spec.box_length),
            "voxel_size": float(spec.voxel_size),
            "N": int(N),
            "nmax": int(spec.nmax),
            "empty_ratio": float(spec.empty_ratio),
            "center_mode": spec.center_mode,
            "rotation": spec.rotation,
            "jitter_std": float(spec.jitter_std),
            "token_dtype": "uint8",
            "special_tokens": {
                "PAD": [int(spec.pad_z), int(N), int(N), int(N)],
                "MASK": [int(spec.mask_z), int(N), int(N), int(N)],
                "EMPTY_Z": int(spec.empty_z),
            },
        },
        "seed": int(args.seed),
        "workers": int(args.workers),
        "max_attempts": int(args.max_attempts),
        "filled_samples": int(filled),
        "failed_slots": int(len(failures)),
        "failures_preview": failures[:50],
        "source_cifs_preview": cif_files[:50],
    }

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("==== build_apt_dataset summary ====")
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "train": [int(n_train), int(spec.nmax), 4],
                "val": [int(n_val), int(spec.nmax), 4],
                "test": [int(n_test), int(spec.nmax), 4],
                "dtype": "uint8",
                "failed_slots": int(len(failures)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
