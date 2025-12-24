#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
APT sample visualization (Plotly)

Modes:
  A) Dataset mode (existing):
      --data-dir <processed_dir> --split {train,val,test} --index <i>
  B) CIF-direct mode (NEW):
      --data-dir <processed_dir> --cif <path/to.cif> [--seed <int>]

Outputs:
  - HTML (Plotly interactive)
  - PNG (optional; requires kaleido)

Notes:
  - Uses manifest.json under --data-dir as the "master spec".
  - For CIF-direct mode, tokenization is performed by src.mivox.preprocess.apt_tokenizer.tokenize_one
    with APTSpec reconstructed from manifest spec.
"""

from __future__ import annotations

import argparse
import json
import sys
import plotly.graph_objects as go

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Plotly
import plotly.express as px

# -------------------------
# sys.path: make project root visible
# -------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_manifest(data_dir: Path) -> Dict[str, Any]:
    p = data_dir / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"manifest.json not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def load_split_npy(data_dir: Path, split: str) -> np.ndarray:
    p = data_dir / f"{split}.npy"
    if not p.exists():
        raise FileNotFoundError(f"{split}.npy not found: {p}")
    return np.load(str(p), mmap_mode="r")


def token_to_label(z: int, pad_z: int, mask_z: int, empty_z: int) -> str:
    # Element symbol if possible
    try:
        from ase.data import chemical_symbols
        if 1 <= z < len(chemical_symbols):
            return chemical_symbols[z]
    except Exception:
        pass

    if z == empty_z:
        return "Empty"
    if z == pad_z:
        return "PAD"
    if z == mask_z:
        return "MASK"
    return f"Z={z}"


def tokens_to_points(
    tokens_u8: np.ndarray,
    *,
    N: int,
    voxel_size: float,
    box_length: float,
    pad_z: int,
    mask_z: int,
    empty_z: int,
    show_empty: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    tokens_u8: [nmax,4] uint8
    Returns arrays:
      xA, yA, zA (Angstrom), z_int, label_str
    """
    tok = tokens_u8.astype(np.int32, copy=False)
    z = tok[:, 0]
    nx = tok[:, 1]
    ny = tok[:, 2]
    nz = tok[:, 3]

    # Filter: drop PAD always (presentation clarity)
    keep = (z != int(pad_z))

    # Optionally drop Empty
    if not show_empty:
        keep = keep & (z != int(empty_z))

    # Also drop out-of-grid coords (PAD coords are N, but PAD already removed)
    keep = keep & (nx >= 0) & (nx < N) & (ny >= 0) & (ny < N) & (nz >= 0) & (nz < N)

    z_k = z[keep]
    nx_k = nx[keep]
    ny_k = ny[keep]
    nz_k = nz[keep]

    # Map grid index to Angstrom coordinate (cell-centered)
    # grid spans [0, box_length] with N voxels of voxel_size; center at 0
    xA = (nx_k.astype(np.float32) + 0.5) * float(voxel_size) - float(box_length) / 2.0
    yA = (ny_k.astype(np.float32) + 0.5) * float(voxel_size) - float(box_length) / 2.0
    zA = (nz_k.astype(np.float32) + 0.5) * float(voxel_size) - float(box_length) / 2.0

    labels = np.array([token_to_label(int(v), pad_z, mask_z, empty_z) for v in z_k], dtype=object)
    return xA, yA, zA, z_k, labels


def write_outputs(fig, out_html: Optional[Path], out_png: Optional[Path]) -> None:
    if out_html is not None:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out_html), include_plotlyjs="cdn")
        print("[saved]", out_html)

    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        # requires kaleido
        fig.write_image(str(out_png))
        print("[saved]", out_png)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=str, help="processed dataset dir (contains manifest.json)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--index", default=0, type=int, help="sample index for dataset mode")

    # NEW: CIF-direct mode
    ap.add_argument("--cif", default=None, type=str, help="(optional) CIF path. If set, visualize CIF->tokenize result.")
    ap.add_argument("--seed", default=0, type=int, help="seed for CIF tokenization (only used with --cif)")

    # output (backward compatible)
    ap.add_argument("--out", default=None, type=str, help="legacy: html output path")
    ap.add_argument("--out-html", default=None, type=str, help="html output path")
    ap.add_argument("--out-png", default=None, type=str, help="png output path (requires kaleido)")

    ap.add_argument("--show-empty", action="store_true", help="include Empty (Z=0) sites in plot")

    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    man = load_manifest(data_dir)
    spec = man["spec"]

    N = int(spec["N"])
    nmax = int(spec["nmax"])
    voxel_size = float(spec["voxel_size"])
    box_length = float(spec["box_length"])
    pad_z = int(spec["special_tokens"]["PAD"][0])
    mask_z = int(spec["special_tokens"]["MASK"][0])
    empty_z = int(spec["special_tokens"]["EMPTY_Z"])

    # Resolve outputs
    out_html = Path(args.out_html) if args.out_html else (Path(args.out) if args.out else None)
    out_png = Path(args.out_png) if args.out_png else None

    # Load tokens
    source_desc = ""
    if args.cif is not None:
        cif_path = Path(args.cif)
        if not cif_path.exists():
            raise FileNotFoundError(f"CIF not found: {cif_path}")

        from ase.io import read as ase_read
        from src.mivox.preprocess.apt_tokenizer import APTSpec, tokenize_one  # type: ignore

        atoms = ase_read(str(cif_path))
        apt_spec = APTSpec(
            box_length=float(spec["box_length"]),
            voxel_size=float(spec["voxel_size"]),
            nmax=int(spec["nmax"]),
            empty_ratio=float(spec["empty_ratio"]),
            jitter_std=float(spec["jitter_std"]),
            rotation=str(spec["rotation"]),
            center_mode=str(spec["center_mode"]),
        )
        arr_u8, _stats = tokenize_one(atoms, apt_spec, seed=int(args.seed))
        tokens_u8 = np.asarray(arr_u8, dtype=np.uint8)
        if tokens_u8.shape != (nmax, 4):
            raise RuntimeError(f"tokenize_one returned shape {tokens_u8.shape}, expected {(nmax,4)}")
        source_desc = f"CIF={cif_path} (seed={args.seed})"
    else:
        arr = load_split_npy(data_dir, args.split)
        if arr.ndim != 3 or arr.shape[1:] != (nmax, 4):
            raise RuntimeError(f"{args.split}.npy has shape {arr.shape}, expected [n,{nmax},4]")
        idx = int(args.index)
        if idx < 0:
            idx = arr.shape[0] + idx
        if not (0 <= idx < arr.shape[0]):
            raise IndexError(f"--index out of range: {args.index} for split={args.split} size={arr.shape[0]}")
        tokens_u8 = np.asarray(arr[idx], dtype=np.uint8)
        source_desc = f"DATA={args.split}.npy index={idx}"

    # Build point cloud
    xA, yA, zA, z_int, labels = tokens_to_points(
        tokens_u8,
        N=N,
        voxel_size=voxel_size,
        box_length=box_length,
        pad_z=pad_z,
        mask_z=mask_z,
        empty_z=empty_z,
        show_empty=bool(args.show_empty),
    )

    # Prepare dataframe-like dict for plotly
    # Use labels (element symbols + specials) for discrete coloring.
    data = {
        "x(Å)": xA,
        "y(Å)": yA,
        "z(Å)": zA,
        "label": labels,
        "Z": z_int.astype(np.int32),
    }

    title = (
        "APT Token Sample (Plotly) | "
        f"{source_desc} | "
        f"N={N} nmax={nmax} voxel={voxel_size}Å box={box_length}Å | "
        f"PAD_Z={pad_z} MASK_Z={mask_z} EMPTY_Z={empty_z}"
    )

    fig = px.scatter_3d(
        data,
        x="x(Å)",
        y="y(Å)",
        z="z(Å)",
        color="label",
        hover_data={"Z": True, "label": True, "x(Å)": True, "y(Å)": True, "z(Å)": True},
        title=title,
    )

    # Improve readability
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(
        legend_title_text="Atom / Special",
        scene=dict(
            xaxis_title="x (Å)",
            yaxis_title="y (Å)",
            zaxis_title="z (Å)",
        ),
        margin=dict(l=0, r=0, t=60, b=0),
    )

    # Defaults if no output specified
    if out_html is None and out_png is None:
        out_html = Path("artifacts/fig/html/p4_1_sample.html")

    write_outputs(fig, out_html=out_html, out_png=out_png)


if __name__ == "__main__":
    main()
