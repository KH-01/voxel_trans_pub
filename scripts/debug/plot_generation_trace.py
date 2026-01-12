#!/usr/bin/env python
# scripts/debug/plot_generation_trace.py
import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def to_real(xyz_int, voxel_size, grid_size, center):
    xyz = np.asarray(xyz_int, dtype=np.float32) * float(voxel_size)
    if center:
        c = (grid_size - 1) / 2.0 * float(voxel_size)
        xyz = xyz - c
    return xyz


def build_html_page(parts, title="plot"):
    # parts: list of html snippets (already full_html=False)
    body = "\n<hr style='margin:24px 0;'>\n".join(parts)
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{ font-family: sans-serif; margin: 16px; }}
    .block {{ margin-bottom: 24px; }}
  </style>
</head>
<body>
{body}
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out-html", default="")
    ap.add_argument("--voxel-size", type=float, default=0.5)
    ap.add_argument("--grid-size", type=int, default=29)
    ap.add_argument("--center", action="store_true")
    ap.add_argument("--plotlyjs", choices=["cdn", "inline", "none"], default="cdn")
    ap.add_argument("--show-final", action="store_true", help="Also plot final tokens colored by Z")
    ap.add_argument("--empty-z", type=int, default=0)
    ap.add_argument("--pad-z", type=int, default=120)
    args = ap.parse_args()

    data = json.loads(Path(args.json).read_text())

    placements = data.get("placements", None)
    if not placements:
        raise SystemExit(
            "No placements found in json.\n"
            "Regenerate with generate_apt.py that writes payload['placements']."
        )

    # Extract placement arrays
    steps = np.array([p.get("step", i) for i, p in enumerate(placements)], dtype=np.int64)
    subs  = np.array([p.get("sub", 0) for p in placements], dtype=np.int64)
    Zs    = np.array([p.get("Z") for p in placements], dtype=np.int64)
    xyz_i = np.array([(p.get("x"), p.get("y"), p.get("z")) for p in placements], dtype=np.int64)
    score = np.array([p.get("score", np.nan) for p in placements], dtype=np.float32)
    pemp  = np.array([p.get("p_empty", np.nan) for p in placements], dtype=np.float32)

    xyz = to_real(xyz_i, args.voxel_size, args.grid_size, args.center)

    # --- 3D trace: placement order (line + markers) ---
    hover = [
        f"idx={i}<br>step={int(s)} sub={int(sb)}<br>Z={int(z)}"
        f"<br>grid=({int(gx)},{int(gy)},{int(gz)})"
        f"<br>pos=({xx:.2f},{yy:.2f},{zz:.2f}) Å"
        f"<br>score={float(sc):.6f} p_empty={float(pe):.6f}"
        for i, (s, sb, z, (gx, gy, gz), (xx, yy, zz), sc, pe)
        in enumerate(zip(steps, subs, Zs, xyz_i, xyz, score, pemp))
    ]

    fig_trace = go.Figure()
    fig_trace.add_trace(go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        mode="lines",
        name="order (line)",
        hoverinfo="skip",
    ))
    fig_trace.add_trace(go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        mode="markers",
        name="placements",
        text=hover,
        hoverinfo="text",
        marker=dict(size=4),
    ))
    fig_trace.update_layout(
        title=f"Generation placements (trace): {Path(args.json).name}",
        scene=dict(
            xaxis_title="x (Å)", yaxis_title="y (Å)", zaxis_title="z (Å)",
            aspectmode="data",
        ),
        legend=dict(itemsizing="constant"),
    )

    # --- 2D time series ---
    fig_ts = go.Figure()
    x_idx = np.arange(len(placements))
    if np.isfinite(score).any():
        fig_ts.add_trace(go.Scatter(x=x_idx, y=score, mode="lines+markers", name="score"))
    if np.isfinite(pemp).any():
        fig_ts.add_trace(go.Scatter(x=x_idx, y=pemp, mode="lines+markers", name="p_empty"))
    fig_ts.update_layout(
        title="score / p_empty over placement index",
        xaxis_title="placement index",
    )

    # --- Optional: final tokens scatter ---
    html_parts = []
    include_plotlyjs = {"cdn": "cdn", "inline": "inline", "none": False}[args.plotlyjs]

    html_parts.append(fig_trace.to_html(full_html=False, include_plotlyjs=include_plotlyjs))
    html_parts.append(fig_ts.to_html(full_html=False, include_plotlyjs=False))

    if args.show_final:
        toks = np.array(data.get("tokens", []), dtype=np.int64)
        if toks.ndim == 2 and toks.shape[1] == 4:
            Zt = toks[:, 0]
            xyz_ti = toks[:, 1:4]
            m = (Zt != args.pad_z) & (Zt != args.empty_z)
            Zt = Zt[m]
            xyz_ti = xyz_ti[m]
            xyz_t = to_real(xyz_ti, args.voxel_size, args.grid_size, args.center)

            fig_final = go.Figure()
            for z in sorted(set(Zt.tolist())):
                mm = (Zt == z)
                fig_final.add_trace(go.Scatter3d(
                    x=xyz_t[mm, 0], y=xyz_t[mm, 1], z=xyz_t[mm, 2],
                    mode="markers",
                    name=f"Z={int(z)}",
                    marker=dict(size=4),
                    hoverinfo="text",
                    text=[f"Z={int(z)}<br>grid={tuple(map(int,g))}" for g in xyz_ti[mm]],
                ))
            fig_final.update_layout(
                title="Final tokens (non-empty, non-pad)",
                scene=dict(
                    xaxis_title="x (Å)", yaxis_title="y (Å)", zaxis_title="z (Å)",
                    aspectmode="data",
                ),
                legend=dict(itemsizing="constant"),
            )
            html_parts.append(fig_final.to_html(full_html=False, include_plotlyjs=False))

    if args.out_html:
        out = Path(args.out_html)
        out.parent.mkdir(parents=True, exist_ok=True)
        page = build_html_page(html_parts, title=Path(args.json).stem)
        out.write_text(page)
        print(f"[saved] {out}")
    else:
        fig_trace.show()
        fig_ts.show()


if __name__ == "__main__":
    main()
