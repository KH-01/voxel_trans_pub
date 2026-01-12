# 変更点の要旨:
# - include_plotlyjs="inline" を選べるようにする
# - legend/hover を元素記号に寄せる（可能ならASE）
# - box枠（任意）を描画

import argparse
from pathlib import Path
import numpy as np
import plotly.graph_objects as go

def z_to_symbol(z: int) -> str:
    try:
        from ase.data import chemical_symbols
        if 0 <= z < len(chemical_symbols):
            return chemical_symbols[z]
    except Exception:
        pass
    return f"Z{z}"

def load_apt_npy(path: Path):
    arr = np.load(path)
    if arr.ndim == 3:
        arr = arr[0]
    return arr

def to_real_coords(xyz_int, voxel_size: float, grid_size: int, center: bool):
    xyz = xyz_int.astype(np.float32) * float(voxel_size)
    if center:
        c = (grid_size - 1) / 2.0 * float(voxel_size)
        xyz = xyz - c
    return xyz

def add_box_edges(fig: go.Figure, L: float):
    # 立方体エッジ（中心が原点想定、[-L/2, L/2]）
    a = -L/2
    b =  L/2
    corners = np.array([
        [a,a,a],[a,a,b],[a,b,a],[a,b,b],
        [b,a,a],[b,a,b],[b,b,a],[b,b,b]
    ], dtype=float)
    edges = [
        (0,1),(0,2),(0,4),
        (3,1),(3,2),(3,7),
        (5,1),(5,4),(5,7),
        (6,2),(6,4),(6,7),
    ]
    xs, ys, zs = [], [], []
    for i,j in edges:
        xs += [corners[i,0], corners[j,0], None]
        ys += [corners[i,1], corners[j,1], None]
        zs += [corners[i,2], corners[j,2], None]
    fig.add_trace(go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode="lines",
        name="box",
        hoverinfo="skip",
        line=dict(width=2),
        showlegend=True,
    ))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", required=True)
    ap.add_argument("--out-html", default="")
    ap.add_argument("--voxel-size", type=float, default=0.5)
    ap.add_argument("--grid-size", type=int, default=29)
    ap.add_argument("--center", action="store_true")
    ap.add_argument("--empty-z", type=int, default=0)
    ap.add_argument("--show-box", action="store_true")
    ap.add_argument("--plotlyjs", choices=["cdn","inline"], default="inline")
    args = ap.parse_args()

    arr = load_apt_npy(Path(args.npy))
    Z = arr[:, 0].astype(int)
    xyz_int = arr[:, 1:4].astype(int)

    mask = (Z != args.empty_z) & (Z >= 0)
    Z = Z[mask]
    xyz_int = xyz_int[mask]
    xyz = to_real_coords(xyz_int, args.voxel_size, args.grid_size, args.center)

    unique_Z = sorted(set(Z.tolist()))
    fig = go.Figure()

    for z in unique_Z:
        m = (Z == z)
        sym = z_to_symbol(int(z))
        hover = [
            f"{sym} (Z={int(z)})<br>"
            f"grid=({int(x)},{int(y)},{int(w)})<br>"
            f"pos=({xx:.2f},{yy:.2f},{zz:.2f}) Å"
            for (x,y,w), (xx,yy,zz) in zip(xyz_int[m], xyz[m])
        ]
        fig.add_trace(go.Scatter3d(
            x=xyz[m,0], y=xyz[m,1], z=xyz[m,2],
            mode="markers",
            name=f"{sym} (Z={z})",
            text=hover,
            hoverinfo="text",
            marker=dict(size=5, opacity=0.85),
        ))

    if args.show_box:
        L = (args.grid_size - 1) * args.voxel_size
        add_box_edges(fig, L=L)

    fig.update_layout(
        title=f"APT scatter: {args.npy}",
        scene=dict(
            xaxis_title="x (Å)", yaxis_title="y (Å)", zaxis_title="z (Å)",
            aspectmode="cube",  # “見た目”優先。正確比が欲しければ data に戻す
        ),
        legend=dict(itemsizing="constant"),
    )

    if args.out_html:
        out = Path(args.out_html)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(out, include_plotlyjs=args.plotlyjs)
        print(f"[saved] {out}")
    else:
        fig.show()

if __name__ == "__main__":
    main()
