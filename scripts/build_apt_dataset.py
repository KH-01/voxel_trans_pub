#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build APT token-sequence dataset from CIF files.

Outputs:
  out_dir/
    train.npy, val.npy, test.npy  (shape: [n_split, NMAX, 4], dtype: uint8)
    manifest.json

Key points:
- split-unit:
    file: CIF files are assigned to train/val/test pools
    base: derived CIFs with same base_name are grouped; pools are assigned by base
- base split uses "element-cover" policy:
    - bases that contain singleton elements (appear in only one base) are forced into train
    - val/test bases must not introduce new elements absent in train
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from tqdm import tqdm

from ase.io import read as ase_read

# --- allow "from src.mivox..." without PYTHONPATH in most cases ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mivox.preprocess.apt_tokenizer import APTSpec, tokenize_one  # noqa: E402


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
            "traceback": traceback.format_exc(limit=8),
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
        n_test = max(0, n_test)
        n_train = n - n_val - n_test
    return n_train, n_val, n_test


def _base_name_from_path(p: Path) -> str:
    # e.g. "Si_diamond__c000_Z014__rz090.cif" -> "Si_diamond"
    stem = p.stem
    if "__" in stem:
        return stem.split("__", 1)[0]
    return stem


def _split_counts_for_groups(n_groups: int, ratios: Tuple[float, float, float]) -> Tuple[int, int, int]:
    tr, va, te = ratios
    if n_groups < 3:
        raise ValueError("n_groups < 3 cannot do 3-way group split.")

    n_val = max(1, int(round(n_groups * va)))
    n_test = max(1, int(round(n_groups * te)))
    # ensure train has at least 1
    n_train = n_groups - n_val - n_test
    if n_train < 1:
        # steal from the larger of val/test
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        n_train = n_groups - n_val - n_test
    if n_train < 1:
        # last resort: keep 1 train, compress val/test
        n_train = 1
        rem = n_groups - 1
        n_val = max(1, rem // 2)
        n_test = rem - n_val
        if n_test < 1:
            n_test = 1
            n_val = rem - 1

    assert n_train + n_val + n_test == n_groups
    return n_train, n_val, n_test


def _make_file_pools(
    cif_files: List[str],
    seed: int,
    ratios: Tuple[float, float, float],
) -> Tuple[List[str], List[str], List[str], Dict[str, Any]]:
    rng = np.random.RandomState(int(seed))
    files = list(cif_files)
    rng.shuffle(files)
    n = len(files)
    n_train, n_val, n_test = _parse_split([ratios[0], ratios[1], ratios[2]], n)
    train_pool = files[:n_train]
    val_pool = files[n_train:n_train + n_val]
    test_pool = files[n_train + n_val:]
    info = {
        "mode": "file",
        "n_files": int(n),
        "train_pool_size": int(len(train_pool)),
        "val_pool_size": int(len(val_pool)),
        "test_pool_size": int(len(test_pool)),
    }
    return train_pool, val_pool, test_pool, info


def _read_elements_from_cif(cif_path: str) -> Set[int]:
    atoms = ase_read(cif_path)
    nums = atoms.get_atomic_numbers()
    return set(int(z) for z in nums)


def _make_base_pools_element_cover(
    cif_files: List[str],
    seed: int,
    ratios: Tuple[float, float, float],
) -> Tuple[List[str], List[str], List[str], Dict[str, Any]]:
    """
    Group CIFs by base_name and assign bases to splits with constraints:
      - singleton-element bases (an element appears in only one base) are forced into train
      - val/test bases must not introduce new elements absent in train
    """
    rng = np.random.RandomState(int(seed))

    # group files by base
    base_to_files: Dict[str, List[str]] = defaultdict(list)
    for f in cif_files:
        b = _base_name_from_path(Path(f))
        base_to_files[b].append(f)

    bases = sorted(base_to_files.keys())
    n_bases = len(bases)
    if n_bases < 3:
        # cannot do 3-way base split reliably; caller should fallback
        return [], [], [], {
            "mode": "base",
            "fallback_reason": "n_groups < 3",
            "n_bases": int(n_bases),
        }

    # representative file per base to infer elements
    base_elems: Dict[str, Set[int]] = {}
    for b in bases:
        rep = sorted(base_to_files[b])[0]
        try:
            base_elems[b] = _read_elements_from_cif(rep)
        except Exception as e:
            raise RuntimeError(f"Failed to read CIF for base={b} rep={rep}: {type(e).__name__}: {e}") from e

    # element -> bases
    elem_to_bases: Dict[int, List[str]] = defaultdict(list)
    for b, elems in base_elems.items():
        for z in elems:
            elem_to_bases[int(z)].append(b)

    # bases forced into train (singleton elements)
    forced_train: Set[str] = set()
    singleton_elements: List[int] = []
    for z, bs in elem_to_bases.items():
        uniq = sorted(set(bs))
        if len(uniq) == 1:
            forced_train.add(uniq[0])
            singleton_elements.append(int(z))
    singleton_elements = sorted(set(singleton_elements))

    # targets in terms of base-count (not file-count)
    n_train_t, n_val_t, n_test_t = _split_counts_for_groups(n_bases, ratios)

    # shuffle bases deterministically (but stable)
    bases_shuf = bases[:]
    rng.shuffle(bases_shuf)

    train_bases: List[str] = []
    val_bases: List[str] = []
    test_bases: List[str] = []

    # 1) start train with forced
    forced_list = [b for b in bases_shuf if b in forced_train]
    train_bases.extend(forced_list)

    # element counts in train for donation logic
    elem_count_train = Counter()
    for b in train_bases:
        elem_count_train.update(base_elems[b])

    def train_elems_set() -> Set[int]:
        return set(elem_count_train.keys())

    remaining = [b for b in bases_shuf if b not in set(train_bases)]

    # 2) any base that would introduce new elements cannot go to val/test -> must go to train
    #    (this grows train elements so other bases can become eligible)
    changed = True
    while changed:
        changed = False
        te = train_elems_set()
        new_remaining: List[str] = []
        for b in remaining:
            if not base_elems[b].issubset(te):
                # must be in train
                train_bases.append(b)
                elem_count_train.update(base_elems[b])
                changed = True
            else:
                new_remaining.append(b)
        remaining = new_remaining

    # 3) now remaining bases are "eligible" (no new elements vs train)
    eligible = remaining[:]  # these can be val/test
    rng.shuffle(eligible)

    need = n_val_t + n_test_t

    # if not enough eligible, try donating redundant bases from train
    if len(eligible) < need:
        # donatable: not forced, and removing it would not remove any element from train
        train_set = set(train_bases)

        def is_donatable(b: str) -> bool:
            if b in forced_train:
                return False
            # for every element in this base, there must be >=2 occurrences in train
            for z in base_elems[b]:
                if elem_count_train[int(z)] < 2:
                    return False
            return True

        donatable = [b for b in train_bases if is_donatable(b)]
        rng.shuffle(donatable)

        for b in donatable:
            if len(eligible) >= need:
                break
            # move b from train -> eligible pool
            train_bases.remove(b)
            for z in base_elems[b]:
                elem_count_train[int(z)] -= 1
                if elem_count_train[int(z)] <= 0:
                    del elem_count_train[int(z)]
            eligible.append(b)

        rng.shuffle(eligible)

    # still not enough: base split with strict element-cover is impossible -> fallback to file split
    if len(eligible) < need:
        info = {
            "mode": "base",
            "policy": "element_cover",
            "n_bases": int(n_bases),
            "n_train_target": int(n_train_t),
            "n_val_target": int(n_val_t),
            "n_test_target": int(n_test_t),
            "forced_train_bases": sorted(set(forced_train)),
            "singleton_elements": singleton_elements,
            "fallback_reason": "not_enough_eligible_bases_for_val_test_under_element_cover",
            "eligible_bases": int(len(eligible)),
        }
        return [], [], [], info

    # assign val/test
    val_bases = eligible[:n_val_t]
    test_bases = eligible[n_val_t:n_val_t + n_test_t]

    # all remaining bases (eligible but not picked) go to train
    picked = set(val_bases) | set(test_bases)
    for b in eligible[n_val_t + n_test_t:]:
        if b not in picked:
            train_bases.append(b)

    # sanity: ensure disjoint and cover all bases
    all_assigned = set(train_bases) | set(val_bases) | set(test_bases)
    if all_assigned != set(bases):
        missing = sorted(set(bases) - all_assigned)
        extra = sorted(all_assigned - set(bases))
        raise RuntimeError(f"Base split assignment mismatch. missing={missing} extra={extra}")

    # build file pools
    def files_of(bs: List[str]) -> List[str]:
        out: List[str] = []
        for b in bs:
            out.extend(sorted(base_to_files[b]))
        return out

    train_pool = files_of(train_bases)
    val_pool = files_of(val_bases)
    test_pool = files_of(test_bases)

    info = {
        "mode": "base",
        "policy": "element_cover",
        "n_files": int(len(cif_files)),
        "n_bases": int(n_bases),
        "n_train_target": int(n_train_t),
        "n_val_target": int(n_val_t),
        "n_test_target": int(n_test_t),
        "train_bases": sorted(train_bases),
        "val_bases": sorted(val_bases),
        "test_bases": sorted(test_bases),
        "forced_train_bases": sorted(set(forced_train)),
        "singleton_elements": singleton_elements,
        "train_pool_size": int(len(train_pool)),
        "val_pool_size": int(len(val_pool)),
        "test_pool_size": int(len(test_pool)),
        "base_preview": {
            "train": sorted(train_bases)[:20],
            "val": sorted(val_bases)[:20],
            "test": sorted(test_bases)[:20],
        },
    }
    return train_pool, val_pool, test_pool, info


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

    p.add_argument("--max-attempts", type=int, default=5, help="max resample attempts per sample slot")
    p.add_argument("--cif-glob", type=str, default="**/*.cif", help="glob under cif-dir")
    p.add_argument("--verbose-errors", action="store_true", help="print full tracebacks for failures")

    p.add_argument("--split-unit", choices=["auto", "file", "base"], default="auto")
    
    args = p.parse_args()
    seed_all(args.seed)

    cif_dir = Path(args.cif_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cif_files = sorted([str(pp) for pp in cif_dir.glob(args.cif_glob) if pp.is_file()])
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
    ratios = (float(args.split[0]), float(args.split[1]), float(args.split[2]))

    # --- build CIF pools (files from which we sample per split) ---
    split_unit_effective = None
    pool_info: Dict[str, Any] = {}

    if args.split_unit == "file":
        train_pool, val_pool, test_pool, pool_info = _make_file_pools(cif_files, args.seed, ratios)
        split_unit_effective = "file"
    elif args.split_unit == "base":
        train_pool, val_pool, test_pool, pool_info = _make_base_pools_element_cover(cif_files, args.seed, ratios)
        if train_pool and val_pool and test_pool:
            split_unit_effective = "base"
        else:
            # fallback to file split
            train_pool, val_pool, test_pool, file_info = _make_file_pools(cif_files, args.seed, ratios)
            pool_info = {"fallback_to_file": True, "base_info": pool_info, "file_info": file_info}
            split_unit_effective = "file(fallback_from_base)"
    else:  # auto
        # decide by number of base groups
        base_names = sorted({_base_name_from_path(Path(f)) for f in cif_files})
        if len(base_names) >= 3:
            train_pool, val_pool, test_pool, pool_info = _make_base_pools_element_cover(cif_files, args.seed, ratios)
            if train_pool and val_pool and test_pool:
                split_unit_effective = "base"
            else:
                train_pool, val_pool, test_pool, file_info = _make_file_pools(cif_files, args.seed, ratios)
                pool_info = {"fallback_to_file": True, "base_info": pool_info, "file_info": file_info}
                split_unit_effective = "file(fallback_from_base)"
        else:
            train_pool, val_pool, test_pool, pool_info = _make_file_pools(cif_files, args.seed, ratios)
            split_unit_effective = "file"

    # create memmaps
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

    # shuffled assignment of sample slots -> split/local index
    order = np.arange(n_total, dtype=np.int64)
    rng = np.random.RandomState(int(args.seed))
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

    pools = {0: train_pool, 1: val_pool, 2: test_pool}
    if len(train_pool) == 0 or len(val_pool) == 0 or len(test_pool) == 0:
        raise RuntimeError(f"Empty CIF pool detected: train={len(train_pool)} val={len(val_pool)} test={len(test_pool)}")

    attempts = np.zeros(n_total, dtype=np.int32)

    def make_job(gidx: int) -> Dict[str, Any]:
        sp = int(split_of[gidx])
        pool = pools[sp]
        # choose a CIF from the split pool
        cif_rng = np.random.RandomState(int(args.seed) + 12345 + sp * 1000)
        cif_path = pool[int(cif_rng.randint(0, len(pool)))]

        # seed must be within uint32 range for RandomState
        # use modular reduction for stability
        raw = int(args.seed) + 1000003 * int(gidx) + 17 * int(attempts[gidx])
        sample_seed = int(raw % (2**32 - 1))
        return {"cif_path": cif_path, "seed": sample_seed, "spec_dict": asdict(spec)}

    max_inflight = max(4, int(args.workers) * 4)
    failures: List[Dict[str, Any]] = []
    filled = 0

    slots = list(range(n_total))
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
        "split_unit_effective": str(split_unit_effective),
        "cif_pools": {
            "train_pool_size": int(len(train_pool)),
            "val_pool_size": int(len(val_pool)),
            "test_pool_size": int(len(test_pool)),
            "train_pool_preview": train_pool[:50],
            "val_pool_preview": val_pool[:50],
            "test_pool_preview": test_pool[:50],
            "pool_info": pool_info,
        },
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
            "split_unit_effective": str(split_unit_effective),
        },
        ensure_ascii=False,
        indent=2
    ))


if __name__ == "__main__":
    main()
