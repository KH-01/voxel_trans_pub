from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure "src/" importable
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mivox.generation.export import ExportConfig, tokens_to_cartesian, write_cif_with_ase, write_xyz  # noqa: E402


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-npy", required=True, help="APT tokens saved as .npy (N,4) or (B,N,4)")
    ap.add_argument("--index", type=int, default=0, help="if input is (B,N,4), pick which sample")
    ap.add_argument("--out-prefix", required=True, help="prefix for outputs (no extension)")

    ap.add_argument("--voxel-size", type=float, default=0.5)
    ap.add_argument("--grid-size", type=int, default=29)
    ap.add_argument("--center", action="store_true")
    ap.add_argument("--no-center", dest="center", action="store_false")
    ap.set_defaults(center=True)
    ap.add_argument("--use-voxel-centers", action="store_true")
    ap.add_argument("--no-voxel-centers", dest="use_voxel_centers", action="store_false")
    ap.set_defaults(use_voxel_centers=True)

    ap.add_argument("--pad-z", type=int, default=120)
    ap.add_argument("--mask-z", type=int, default=121)
    ap.add_argument("--empty-z", type=int, default=0)

    ap.add_argument("--write-cif", action="store_true", help="also export CIF (requires ase)")
    args = ap.parse_args()

    arr = np.load(args.in_npy, mmap_mode="r")
    if arr.ndim == 2:
        toks = arr
    elif arr.ndim == 3:
        if not (0 <= args.index < arr.shape[0]):
            raise ValueError(f"--index out of range: {args.index} (0..{arr.shape[0]-1})")
        toks = arr[args.index]
    else:
        raise ValueError(f"Expected (N,4) or (B,N,4); got {arr.shape}")

    if toks.shape[-1] != 4:
        raise ValueError(f"Expected last dim=4; got {toks.shape}")

    tokens_list: List[Tuple[int, int, int, int]] = [tuple(map(int, t.tolist())) for t in toks]

    cfg = ExportConfig(
        voxel_size=float(args.voxel_size),
        grid_size=int(args.grid_size),
        center=bool(args.center),
        use_voxel_centers=bool(args.use_voxel_centers),
        pad_z=int(args.pad_z),
        mask_z=int(args.mask_z),
        empty_z=int(args.empty_z),
    )

    Z, pos = tokens_to_cartesian(tokens_list, cfg)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # meta
    L = cfg.grid_size * cfg.voxel_size
    meta: Dict[str, Any] = {
        "in_npy": args.in_npy,
        "index": int(args.index),
        "num_atoms": int(len(Z)),
        "voxel_size": float(cfg.voxel_size),
        "grid_size": int(cfg.grid_size),
        "box_length": float(L),
        "center": bool(cfg.center),
        "use_voxel_centers": bool(cfg.use_voxel_centers),
        "pad_z": int(cfg.pad_z),
        "mask_z": int(cfg.mask_z),
        "empty_z": int(cfg.empty_z),
    }
    save_json(Path(str(out_prefix) + ".meta.json"), meta)

    # xyz
    write_xyz(
        Path(str(out_prefix) + ".xyz"),
        Z,
        pos,
        comment=f"box_length={L:.3f} voxel_size={cfg.voxel_size:.3f} grid_size={cfg.grid_size} center={cfg.center}",
    )
    print(f"[saved] {out_prefix}.xyz", flush=True)
    print(f"[saved] {out_prefix}.meta.json", flush=True)

    if args.write_cif:
        write_cif_with_ase(
            Path(str(out_prefix) + ".cif"),
            Z,
            pos,
            cell_length=float(L),
            pbc=True,
        )
        print(f"[saved] {out_prefix}.cif", flush=True)


if __name__ == "__main__":
    main()
