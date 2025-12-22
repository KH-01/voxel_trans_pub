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
    MASK = (121, N, N, N)
- center-mode: random|all|oxygen
- rotation: discrete (0/90/180/270 z-rot) | random (continuous z-rot)
- jitter-std optional
- PBC: best-effort supercell repeat
- crop: [-L/2, L/2)
- voxelize: floor((x+L/2)/Box)
- collisions: keep atom closer to origin
- empty atoms: near-neighbor 6 directions, target ~ Nreal * empty_ratio
- NMAX: truncate by center distance, pad with PAD

IMPORTANT FOR AUGMENTED CIFs:
- If CIF filenames contain derived variants like:
    Base__c###_Z###__rz###.cif
  then you MUST avoid leakage across train/val/test by grouping by base_name.
  This script supports:
    --split-unit base
  or
    --split-unit auto (default): switches to base grouping if duplicates exist.
"""

from __future__ import annotations

import sys
import argparse
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from ase.io import read as ase_read

# NOTE: keep this import path consistent with your repo setup
from src.mivox.preprocess.apt_tokenizer import APTSpec, tokenize_one


# -----------------------------
# Seed helper (best-effort)
# -----------------------------
def seed_all(seed: int) -> None:
    try:
        from src.mivox.utils.seed import seed_all as _seed_all  # type: ignore
        _seed_all(seed)
        return
    except Exception:
        pass
    np.random.seed(int(seed))


def _seed_u32(seed: int) -> int:
    """
    Ensure seed is in [0, 2**32 - 2] to satisfy numpy RandomState requirements robustly.
    (RandomState expects 0 <= seed < 2**32)
    """
    m = (2**32) - 1
    s = int(seed) % m
    if s < 0:
        s += m
    return s


# -----------------------------
# Worker cache (per-process)
# -----------------------------
_ATOMS_CACHE: Dict[str, Any] = {}


def _load_atoms_cached(cif_path: str):
    if cif_path in _ATOMS_CACHE:
        return _ATOMS_CACHE[cif_path].copy()
    atoms = ase_read(cif_path)
    _ATOMS_CACHE[cif_path] = atoms
    return atoms.copy()


def _worker_one(job: Dict[str, Any]) -> Dict[str, Any]:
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
        n_test = 0
        n_train = n - n_val - n_test
    return n_train, n_val, n_test


def _base_name_from_path(cif_path: str) -> str:
    """
    Extract base_name for leakage-free splitting.
    - If augmented: Base__c###_Z###__rz###.cif -> Base
    - If not augmented: Foo.cif -> Foo
    """
    stem = Path(cif_path).stem
    return stem.split("__")[0] if "__" in stem else stem


def _make_cif_pools(
    cif_files: List[str],
    split: List[float],
    seed: int,
    split_unit: str,  # "auto" | "file" | "base"
) -> Dict[str, Any]:
    """
    Returns:
      {
        "split_unit_effective": "file"|"base",
        "train_pool": [cif_path...],
        "val_pool":   [cif_path...],
        "test_pool":  [cif_path...],
        "group_info": {...}  # optional stats
      }
    """
    rng = np.random.RandomState(_seed_u32(seed) + 12345)

    # Decide effective mode
    base_names = [_base_name_from_path(p) for p in cif_files]
    uniq, counts = np.unique(np.asarray(base_names, dtype=object), return_counts=True)
    has_duplicates = bool(np.any(counts >= 2))

    if split_unit == "auto":
        split_unit_eff = "base" if has_duplicates else "file"
    elif split_unit in ("file", "base"):
        split_unit_eff = split_unit
    else:
        raise ValueError("--split-unit must be auto|file|base")

    if split_unit_eff == "file":
        # Shuffle file list then slice by counts
        idx = np.arange(len(cif_files))
        rng.shuffle(idx)
        n_train, n_val, n_test = _parse_split(split, len(cif_files))
        train_pool = [cif_files[i] for i in idx[:n_train]]
        val_pool = [cif_files[i] for i in idx[n_train:n_train + n_val]]
        test_pool = [cif_files[i] for i in idx[n_train + n_val:]]
        return {
            "split_unit_effective": "file",
            "train_pool": train_pool,
            "val_pool": val_pool,
            "test_pool": test_pool,
            "group_info": {
                "num_files": int(len(cif_files)),
                "num_base_names": int(len(uniq)),
                "has_duplicates": has_duplicates,
            },
        }

    # base grouping
    groups: Dict[str, List[str]] = {}
    for p in cif_files:
        b = _base_name_from_path(p)
        groups.setdefault(b, []).append(p)

    bases = sorted(groups.keys())
    rng.shuffle(bases)

    n_groups = len(bases)
    if n_groups < 3:
        # Not enough groups to form train/val/test meaningfully; fallback to file split
        # (Still deterministic; better than empty pools.)
        idx = np.arange(len(cif_files))
        rng.shuffle(idx)
        n_train, n_val, n_test = _parse_split(split, len(cif_files))
        train_pool = [cif_files[i] for i in idx[:n_train]]
        val_pool = [cif_files[i] for i in idx[n_train:n_train + n_val]]
        test_pool = [cif_files[i] for i in idx[n_train + n_val:]]
        return {
            "split_unit_effective": "file(fallback_from_base_due_to_few_groups)",
            "train_pool": train_pool,
            "val_pool": val_pool,
            "test_pool": test_pool,
            "group_info": {
                "num_files": int(len(cif_files)),
                "num_base_names": int(n_groups),
                "has_duplicates": has_duplicates,
                "fallback_reason": "n_groups < 3",
            },
        }

    g_train, g_val, g_test = _parse_split(split, n_groups)

    # Ensure each split gets at least 1 group if possible
    # (Minor adjustment in extreme splits)
    if g_train == 0:
        g_train = 1
    if g_val == 0:
        g_val = 1
    if g_train + g_val >= n_groups:
        g_val = max(1, n_groups - g_train - 1)
    g_test = n_groups - g_train - g_val
    if g_test <= 0:
        g_test = 1
        if g_train > 1:
            g_train -= 1
        else:
            g_val = max(1, g_val - 1)
        g_test = n_groups - g_train - g_val

    train_bases = bases[:g_train]
    val_bases = bases[g_train:g_train + g_val]
    test_bases = bases[g_train + g_val:]

    train_pool = [p for b in train_bases for p in groups[b]]
    val_pool = [p for b in val_bases for p in groups[b]]
    test_pool = [p for b in test_bases for p in groups[b]]

    return {
        "split_unit_effective": "base",
        "train_pool": train_pool,
        "val_pool": val_pool,
        "test_pool": test_pool,
        "group_info": {
            "num_files": int(len(cif_files)),
            "num_base_names": int(n_groups),
            "has_duplicates": has_duplicates,
            "train_base_names_preview": train_bases[:50],
            "val_base_names_preview": val_bases[:50],
            "test_base_names_preview": test_bases[:50],
        },
    }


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

    # NEW: leakage-safe split
    p.add_argument("--split-unit", type=str, choices=["auto", "file", "base"], default="auto",
                   help="auto: base if duplicates exist else file. base: group by base_name derived from filename stem before '__'.")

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

    # Determine CIF pools per split (file-split or base-group-split)
    pools = _make_cif_pools(
        cif_files=cif_files,
        split=list(args.split),
        seed=int(args.seed),
        split_unit=str(args.split_unit),
    )
    train_pool: List[str] = pools["train_pool"]
    val_pool: List[str] = pools["val_pool"]
    test_pool: List[str] = pools["test_pool"]

    if len(train_pool) == 0 or len(val_pool) == 0 or len(test_pool) == 0:
        # Hard error: cannot sample in some split. Better to fail early.
        raise RuntimeError(
            f"Split pools invalid (empty). "
            f"train_pool={len(train_pool)} val_pool={len(val_pool)} test_pool={len(test_pool)}. "
            f"Try more CIFs, or set --split-unit file."
        )

    # shuffled assignment of global samples -> split/local index
    order = np.arange(n_total, dtype=np.int64)
    rng = np.random.RandomState(_seed_u32(int(args.seed)))
    rng.shuffle(order)

    split_of = np.empty(n_total, dtype=np.int8)
    local_of = np.empty(n_total, dtype=np.int64)

    counters = {"train": 0, "val": 0, "test": 0}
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
        pad = spec.pad_token()
        mm[:] = pad[None, None, :]
        return mm

    train_mm = _open_split("train", n_train)
    val_mm = _open_split("val", n_val)
    test_mm = _open_split("test", n_test)
    split_mms = {0: train_mm, 1: val_mm, 2: test_mm}

    # generation loop with resampling attempts
    failures: List[Dict[str, Any]] = []
    filled = 0
    slots = list(range(n_total))
    attempts = np.zeros(n_total, dtype=np.int32)

    def _pool_for_split(sp: int) -> List[str]:
        return train_pool if sp == 0 else (val_pool if sp == 1 else test_pool)

    def make_job(gidx: int) -> Dict[str, Any]:
        sp = int(split_of[gidx])
        pool = _pool_for_split(sp)

        # deterministic seed per sample (bounded to uint32 range)
        raw = int(args.seed) + 1000003 * int(gidx) + 17 * int(attempts[gidx])
        sample_seed = _seed_u32(raw)

        # deterministic CIF choice per sample_seed (so retries still deterministic via attempts)
        pick_rng = np.random.RandomState(sample_seed)
        cif_path = pool[int(pick_rng.randint(0, len(pool)))]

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
        "created_at": str(os.environ.get("SOURCE_DATE_EPOCH", "")) or None,
        "cif_dir": str(cif_dir),
        "cif_glob": args.cif_glob,
        "num_cifs_found": int(len(cif_files)),
        "num_samples_requested": int(n_total),
        "split": {"train": int(n_train), "val": int(n_val), "test": int(n_test)},
        "split_unit": str(args.split_unit),
        "split_unit_effective": pools.get("split_unit_effective"),
        "cif_pools": {
            "train_pool_size": int(len(train_pool)),
            "val_pool_size": int(len(val_pool)),
            "test_pool_size": int(len(test_pool)),
            "train_pool_preview": train_pool[:30],
            "val_pool_preview": val_pool[:30],
            "test_pool_preview": test_pool[:30],
        },
        "group_info": pools.get("group_info", {}),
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
    print(json.dumps(
        {
            "out_dir": str(out_dir),
            "train": [int(n_train), int(spec.nmax), 4],
            "val": [int(n_val), int(spec.nmax), 4],
            "test": [int(n_test), int(spec.nmax), 4],
            "dtype": "uint8",
            "failed_slots": int(len(failures)),
            "split_unit_effective": pools.get("split_unit_effective"),
        },
        ensure_ascii=False,
        indent=2
    ))


if __name__ == "__main__":
    main()
