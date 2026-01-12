"""
Inspect a checkpoint (.ckpt/.pt/.pth) to help diagnose key mismatches.

Usage:
  python scripts/generation/inspect_ckpt.py --ckpt runs/.../best.ckpt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mivox.models.ckpt_compat import extract_state_dict, load_raw_checkpoint  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--head", type=int, default=50, help="How many keys to show from the start")
    ap.add_argument("--tail", type=int, default=20, help="How many keys to show from the end")
    args = ap.parse_args()

    ckpt_obj = load_raw_checkpoint(args.ckpt, map_location="cpu")

    if isinstance(ckpt_obj, dict):
        print("==== checkpoint top-level keys ====")
        for k in sorted(ckpt_obj.keys()):
            v = ckpt_obj[k]
            t = type(v).__name__
            print(f"- {k}: {t}")
        print("===================================")

    sd = extract_state_dict(ckpt_obj)
    keys = list(sd.keys())

    print(f"state_dict keys: {len(keys)}")
    if keys:
        print("-- head --")
        for k in keys[: args.head]:
            shape = tuple(sd[k].shape) if hasattr(sd[k], "shape") else None
            print(f"{k}  shape={shape}")
        print("-- tail --")
        for k in keys[-args.tail :]:
            shape = tuple(sd[k].shape) if hasattr(sd[k], "shape") else None
            print(f"{k}  shape={shape}")

    # Quick heuristic: show most common prefixes
    prefix_count: Dict[str, int] = {}
    for k in keys:
        p = k.split(".", 1)[0]
        prefix_count[p] = prefix_count.get(p, 0) + 1

    print("-- common prefixes (top 20) --")
    for p, c in sorted(prefix_count.items(), key=lambda x: x[1], reverse=True)[:20]:
        print(f"{p}: {c}")


if __name__ == "__main__":
    main()
