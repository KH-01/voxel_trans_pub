from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np

# --- src を import できるようにする（既存repoの流儀が不明なため保険） ---
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mivox.preprocess.apt_tokenizer import APTTokenizer, APTTokenizerConfig


def _call_repo_seed(seed: int) -> None:
    """
    要件: src/mivox/utils/seed.py を使って乱数統制すること。
    ただし seed.py のAPIが不明なため、存在する関数を探索して呼び出し、失敗時はフォールバック。
    """
    try:
        from mivox.utils import seed as seed_mod  # type: ignore
        for fn in ("set_seed", "seed_everything", "set_global_seed", "set_random_seed"):
            if hasattr(seed_mod, fn):
                getattr(seed_mod, fn)(int(seed))
                return
    except Exception:
        pass

    # フォールバック（最小限）
    import random
    random.seed(int(seed))
    np.random.seed(int(seed))


def _list_cifs(cif_dir: Path) -> List[Path]:
    exts = (".cif", ".CIF")
    files = []
    for p in cif_dir.glob("**/*"):
        if p.is_file() and p.suffix in exts:
            files.append(p)
    files.sort()
    return files


def _scan_cifs(cif_files: List[Path]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    """
    CIFメタ情報をスキャンし、center選択に必要な情報だけ保持する。
    失敗したCIFはスキップし、(path, reason) を返す。
    """
    meta: List[Dict[str, Any]] = []
    skipped: List[Tuple[str, str]] = []

    try:
        from ase.io import read as ase_read
    except Exception as e:
        raise ImportError("ASE が必要です。") from e

    for f in cif_files:
        try:
            atoms = ase_read(str(f))
            nums = atoms.get_atomic_numbers()
            if len(nums) == 0:
                skipped.append((str(f), "natoms=0"))
                continue
            oxy = np.where(np.asarray(nums, dtype=np.int32) == 8)[0].astype(int).tolist()
            meta.append(
                {
                    "path": str(f),
                    "natoms": int(len(nums)),
                    "oxygen_indices": oxy,
                }
            )
        except Exception as e:
            skipped.append((str(f), f"read_failed: {repr(e)}"))
            continue

    return meta, skipped


def _build_center_pool_all(meta: List[Dict[str, Any]]) -> List[Tuple[str, int]]:
    pool: List[Tuple[str, int]] = []
    for m in meta:
        p = m["path"]
        n = int(m["natoms"])
        for i in range(n):
            pool.append((p, i))
    return pool


def _compute_split_counts(num_samples: int, split: List[float]) -> Tuple[int, int, int]:
    if len(split) != 3:
        raise ValueError("--split must have 3 floats: train val test")
    s = float(split[0] + split[1] + split[2])
    if s <= 0:
        raise ValueError("Invalid split sum")
    # 正規化
    split = [float(x) / s for x in split]
    n_train = int(num_samples * split[0])
    n_val = int(num_samples * split[1])
    n_test = num_samples - n_train - n_val
    return n_train, n_val, n_test


# --- multiprocessing 用グローバル（spawnでも動く形） ---
_WORKER_TOKENIZER: Optional[APTTokenizer] = None


def _worker_init(cfg_dict: Dict[str, Any]) -> None:
    global _WORKER_TOKENIZER
    cfg = APTTokenizerConfig(**cfg_dict)
    _WORKER_TOKENIZER = APTTokenizer(cfg)


def _worker_job(job: Dict[str, Any]) -> Tuple[int, Optional[np.ndarray], Dict[str, Any], Optional[str]]:
    """
    return: (index, tokens or None, stats, error_message or None)
    """
    global _WORKER_TOKENIZER
    assert _WORKER_TOKENIZER is not None

    idx = int(job["index"])
    cif_path = str(job["cif_path"])
    center_index = int(job["center_index"])
    seed = int(job["seed"])
    rot_param = job.get("rotation_param", None)

    try:
        tokens, stats = _WORKER_TOKENIZER.tokenize_cif(
            cif_path=cif_path,
            center_index=center_index,
            seed=seed,
            rotation_param=rot_param,
        )
        return idx, tokens, stats, None
    except Exception as e:
        stage = job.get("stage", "tokenize")
        msg = f"[{stage}] failed: cif={cif_path}, center={center_index}, seed={seed}, err={repr(e)}"
        return idx, None, {"cif": cif_path, "center_index": center_index, "seed": seed}, msg


def main() -> None:
    parser = argparse.ArgumentParser(description="Build APT token-sequence dataset from CIFs.")
    parser.add_argument("--cif-dir", type=str, default="data/raw/c2db/cif")
    parser.add_argument("--out-dir", type=str, required=True)

    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1])

    parser.add_argument("--box-length", type=float, default=14.5)
    parser.add_argument("--voxel-size", type=float, default=0.5)
    parser.add_argument("--nmax", type=int, default=550)

    parser.add_argument("--empty-ratio", type=float, default=0.5)
    parser.add_argument("--center-mode", type=str, default="random", choices=["random", "all", "oxygen"])
    parser.add_argument("--rotation", type=str, default="discrete", choices=["discrete", "random"])
    parser.add_argument("--jitter-std", type=float, default=0.0)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)

    args = parser.parse_args()

    cif_dir = Path(args.cif_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _call_repo_seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))

    # 導出 N（ハードコード禁止）
    N = int(round(float(args.box_length) / float(args.voxel_size)))
    if N <= 0:
        raise ValueError(f"Invalid N computed: N={N}")

    # CIF列挙
    cif_files = _list_cifs(cif_dir)
    if len(cif_files) == 0:
        raise FileNotFoundError(f"No CIF files found under: {cif_dir}")

    # スキャン（center選択用メタ情報）
    meta, skipped_cifs = _scan_cifs(cif_files)
    if len(meta) == 0:
        raise RuntimeError("All CIF files failed to read or had natoms=0.")

    # サンプル計画（再現性のため事前確定）
    num_samples = int(args.num_samples)
    n_train, n_val, n_test = _compute_split_counts(num_samples, list(args.split))

    # per-sample seed（並列でも順序依存しない）
    sample_seeds = rng.integers(0, 2**32 - 1, size=num_samples, dtype=np.uint32)

    # (cif_path, center_index) を決定
    jobs: List[Dict[str, Any]] = []

    oxygen_fallback_count = 0

    if args.center_mode == "all":
        pool = _build_center_pool_all(meta)
        if len(pool) == 0:
            raise RuntimeError("center-mode=all but pool is empty.")

        # 決定性のため shuffle してから順に使う
        order = rng.permutation(len(pool))
        pool_shuffled = [pool[i] for i in order]

        for i in range(num_samples):
            cif_path, center_index = pool_shuffled[i % len(pool_shuffled)]
            jobs.append({"index": i, "cif_path": cif_path, "center_index": int(center_index), "seed": int(sample_seeds[i])})

    else:
        # random / oxygen: CIFをランダム選択
        for i in range(num_samples):
            m = meta[int(rng.integers(0, len(meta)))]
            cif_path = str(m["path"])
            natoms = int(m["natoms"])

            if args.center_mode == "random":
                center_index = int(rng.integers(0, natoms))

            elif args.center_mode == "oxygen":
                oxy = list(m["oxygen_indices"])
                if len(oxy) > 0:
                    center_index = int(oxy[int(rng.integers(0, len(oxy)))])
                else:
                    # fallback 明記: 酸素が無い場合は全原子からrandom
                    oxygen_fallback_count += 1
                    center_index = int(rng.integers(0, natoms))
            else:
                raise ValueError(f"Unknown center-mode: {args.center_mode}")

            jobs.append({"index": i, "cif_path": cif_path, "center_index": int(center_index), "seed": int(sample_seeds[i])})

    # rotationパラメータも事前確定（決定性）
    if args.rotation == "discrete":
        ks = rng.integers(0, 4, size=num_samples, dtype=np.int32)
        for i in range(num_samples):
            jobs[i]["rotation_param"] = int(ks[i])
    else:
        angles = rng.random(size=num_samples) * (2.0 * np.pi)
        for i in range(num_samples):
            jobs[i]["rotation_param"] = float(angles[i])

    # tokenizer cfg
    tok_cfg = APTTokenizerConfig(
        box_length=float(args.box_length),
        voxel_size=float(args.voxel_size),
        nmax=int(args.nmax),
        empty_ratio=float(args.empty_ratio),
        rotation=str(args.rotation),
        jitter_std=float(args.jitter_std),
    )

    # 出力配列（小ファイル乱立禁止: splitごとに1ファイル）
    train_path = out_dir / "train.npy"
    val_path = out_dir / "val.npy"
    test_path = out_dir / "test.npy"

    train_mm = np.lib.format.open_memmap(train_path, mode="w+", dtype=np.uint8, shape=(n_train, tok_cfg.nmax, 4))
    val_mm = np.lib.format.open_memmap(val_path, mode="w+", dtype=np.uint8, shape=(n_val, tok_cfg.nmax, 4))
    test_mm = np.lib.format.open_memmap(test_path, mode="w+", dtype=np.uint8, shape=(n_test, tok_cfg.nmax, 4))

    # 書き込み先の参照（global index -> split index）
    def _target_for_global_index(gidx: int) -> Tuple[np.memmap, int, str]:
        if gidx < n_train:
            return train_mm, gidx, "train"
        if gidx < n_train + n_val:
            return val_mm, gidx - n_train, "val"
        return test_mm, gidx - n_train - n_val, "test"

    # stats
    total_collisions = 0
    total_real = 0
    total_empty = 0
    failed_samples: List[str] = []
    written = 0

    # 実行
    workers = int(args.workers)
    if workers <= 0:
        tokenizer = APTTokenizer(tok_cfg)
        for job in jobs:
            idx, tokens, stats, err = _worker_job_with_local(tokenizer, job)
            if err is not None or tokens is None:
                failed_samples.append(err or f"unknown_error idx={idx}")
                continue

            mm, loc, split_name = _target_for_global_index(idx)
            mm[loc] = tokens

            total_collisions += int(stats.get("collisions", 0))
            total_real += int(stats.get("n_real", 0))
            total_empty += int(stats.get("n_empty", 0))

            written += 1
            if written % 2000 == 0:
                print(f"[build_apt_dataset] written={written}/{num_samples} (failed={len(failed_samples)})")

    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        cfg_dict = asdict(tok_cfg)

        with ctx.Pool(processes=workers, initializer=_worker_init, initargs=(cfg_dict,)) as pool:
            # imap_unordered で高速化（idxで書き込み先を決めるため順不同OK）
            for (idx, tokens, stats, err) in pool.imap_unordered(_worker_job, jobs, chunksize=64):
                if err is not None or tokens is None:
                    failed_samples.append(err or f"unknown_error idx={idx}")
                    continue

                mm, loc, split_name = _target_for_global_index(idx)
                mm[loc] = tokens

                total_collisions += int(stats.get("collisions", 0))
                total_real += int(stats.get("n_real", 0))
                total_empty += int(stats.get("n_empty", 0))

                written += 1
                if written % 5000 == 0:
                    print(f"[build_apt_dataset] written={written}/{num_samples} (failed={len(failed_samples)})")

    # flush
    train_mm.flush()
    val_mm.flush()
    test_mm.flush()

    # manifest
    manifest: Dict[str, Any] = {
        "format": "apt_tokens_v1",
        "dtype": "uint8",
        "shape_per_sample": [int(tok_cfg.nmax), 4],
        "num_samples_requested": int(num_samples),
        "num_samples_written": int(written),
        "num_samples_failed": int(len(failed_samples)),
        "splits": {
            "train": {"path": "train.npy", "num_samples": int(n_train)},
            "val": {"path": "val.npy", "num_samples": int(n_val)},
            "test": {"path": "test.npy", "num_samples": int(n_test)},
        },
        "params": {
            "box_length": float(tok_cfg.box_length),
            "voxel_size": float(tok_cfg.voxel_size),
            "N": int(N),
            "nmax": int(tok_cfg.nmax),
            "empty_ratio": float(tok_cfg.empty_ratio),
            "center_mode": str(args.center_mode),
            "rotation": str(args.rotation),
            "jitter_std": float(tok_cfg.jitter_std),
            "seed": int(args.seed),
        },
        "special_tokens": {
            "EMPTY": {"Z": 0},
            "PAD": {"Z": int(tok_cfg.pad_z), "nx": int(N), "ny": int(N), "nz": int(N)},
            "MASK": {"Z": int(tok_cfg.mask_z), "nx": int(N), "ny": int(N), "nz": int(N)},
        },
        "source_cifs": {
            "cif_dir": str(cif_dir),
            "num_cifs_total_found": int(len(cif_files)),
            "num_cifs_scanned_ok": int(len(meta)),
            "num_cifs_skipped": int(len(skipped_cifs)),
            "skipped": [{"path": p, "reason": r} for (p, r) in skipped_cifs[:200]],
            "note": "skipped list is truncated to first 200 entries for manifest size control",
        },
        "sampling": {
            "oxygen_fallback_count": int(oxygen_fallback_count) if args.center_mode == "oxygen" else 0,
            "note": "center-mode=oxygen fallback: if no oxygen atoms, choose random center among all atoms",
        },
        "stats": {
            "total_collisions": int(total_collisions),
            "mean_real_atoms": float(total_real / max(1, written)),
            "mean_empty_atoms": float(total_empty / max(1, written)),
        },
        "failures": {
            "examples": failed_samples[:50],
            "note": "failure messages truncated to first 50 entries",
        },
    }

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("==== APT dataset build done ====")
    print(f"out_dir: {out_dir}")
    print(f"written: {written}/{num_samples} (failed={len(failed_samples)})")
    print(f"train/val/test: {n_train}/{n_val}/{n_test}")
    print(f"N={N}, nmax={tok_cfg.nmax}, dtype=uint8")
    print(f"collisions_total={total_collisions}, oxygen_fallback={oxygen_fallback_count}")


def _worker_job_with_local(tokenizer: APTTokenizer, job: Dict[str, Any]) -> Tuple[int, Optional[np.ndarray], Dict[str, Any], Optional[str]]:
    idx = int(job["index"])
    cif_path = str(job["cif_path"])
    center_index = int(job["center_index"])
    seed = int(job["seed"])
    rot_param = job.get("rotation_param", None)
    try:
        tokens, stats = tokenizer.tokenize_cif(
            cif_path=cif_path,
            center_index=center_index,
            seed=seed,
            rotation_param=rot_param,
        )
        return idx, tokens, stats, None
    except Exception as e:
        msg = f"[tokenize] failed: cif={cif_path}, center={center_index}, seed={seed}, err={repr(e)}"
        return idx, None, {"cif": cif_path, "center_index": center_index, "seed": seed}, msg


if __name__ == "__main__":
    main()
