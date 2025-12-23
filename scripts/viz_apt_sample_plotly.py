#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plotly 3D quicklook for APT tokens: [Z, x, y, z] with discrete coords in [0..N].

Usage:
python scripts/viz_apt_sample_plotly.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --split val --index 0 \
  --out runs/apt_mlm/_viz/sample_val_0000.html
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import plotly.graph_objects as go

def load_manifest(data_dir: Path) -> dict:
    p = data_dir / "manifest.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="val", choices=["train","val","test"])
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--show-empty", action="store_true", help="include Z==0 points")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    mani = load_manifest(data_dir)
    N = int(mani["spec"]["N"])
    PAD_Z = int(mani["spec"]["special_tokens"]["PAD"][0])

    arr = np.load(str(data_dir / f"{args.split}.npy"), mmap_mode="r")
    tok = arr[int(args.index)]  # [nmax,4]
    z = tok[:,0].astype(np.int32)
    x = tok[:,1].astype(np.int32)
    y = tok[:,2].astype(np.int32)
    zz = tok[:,3].astype(np.int32)

    valid = (z != PAD_Z)
    if not args.show_empty:
        valid = valid & (z != 0)

    z, x, y, zz = z[valid], x[valid], y[valid], zz[valid]

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=zz,
        mode="markers",
        marker=dict(
            size=4,
            color=z,  # color by Z
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="Z"),
            opacity=0.9,
        ),
        hovertemplate="Z=%{marker.color}<br>x=%{x} y=%{y} z=%{z}<extra></extra>",
        name="atoms"
    ))

    fig.update_layout(
        title=f"APT sample: split={args.split} index={args.index} (N={N})",
        scene=dict(
            xaxis=dict(range=[0, N], title="x"),
            yaxis=dict(range=[0, N], title="y"),
            zaxis=dict(range=[0, N], title="z"),
            aspectmode="cube",
        ),
        margin=dict(l=0,r=0,b=0,t=40),
    )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out), include_plotlyjs="cdn")
        print("saved:", out)
    else:
        fig.show()

if __name__ == "__main__":
    main()
