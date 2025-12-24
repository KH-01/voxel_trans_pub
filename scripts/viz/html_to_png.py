#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import plotly.graph_objects as go


def _extract_balanced(s: str, start: int, open_ch: str, close_ch: str) -> tuple[str, int]:
    """
    Extract substring with balanced brackets starting at s[start] == open_ch.
    Handles JSON strings with escapes in a best-effort way.
    Returns (substring, end_index_exclusive).
    """
    assert s[start] == open_ch
    depth = 0
    i = start
    in_str = False
    esc = False

    while i < len(s):
        ch = s[i]

        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return s[start : i + 1], i + 1

        i += 1

    raise ValueError("Failed to extract balanced JSON block from HTML.")


def load_figure_from_html(html_path: Path) -> go.Figure:
    s = html_path.read_text(encoding="utf-8", errors="ignore")

    key = "Plotly.newPlot("
    k = s.find(key)
    if k < 0:
        raise ValueError("Plotly.newPlot(...) not found in HTML. Is this a plotly HTML?")

    # Find the first "[" after Plotly.newPlot(  => data list
    i_data = s.find("[", k)
    if i_data < 0:
        raise ValueError("Data '[' not found after Plotly.newPlot(")

    data_str, j = _extract_balanced(s, i_data, "[", "]")

    # Find the next "{" after data => layout dict
    i_layout = s.find("{", j)
    if i_layout < 0:
        raise ValueError("Layout '{' not found after data block")

    layout_str, _ = _extract_balanced(s, i_layout, "{", "}")

    data = json.loads(data_str)
    layout = json.loads(layout_str)
    fig = go.Figure(data=data, layout=layout)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-html", required=True)
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--scale", type=float, default=2.0)
    args = ap.parse_args()

    in_html = Path(args.in_html)
    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig = load_figure_from_html(in_html)

    # ここはローカルで実行する前提（Chrome/画像エンジンが使える環境）
    fig.write_image(
        str(out_png),
        width=args.width,
        height=args.height,
        scale=args.scale,
    )
    print("[saved]", out_png)


if __name__ == "__main__":
    main()
