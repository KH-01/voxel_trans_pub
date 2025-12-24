#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compatibility wrapper.

If you previously used `scripts/data/acquire_from_db.py`, keep that command working by
delegating to `scripts/data/acquire_cif.py --source optimade`.

For the new workflow, prefer using `scripts/data/acquire_cif.py` directly.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="data/raw/collected/cif")
    p.add_argument("--optimade-base", type=str, default="https://optimade.materialscloud.org/main/mc3d-pbe-v1")
    p.add_argument("--optimade-filter", type=str, default='nperiodic_dimensions=3')
    p.add_argument("--max-structures", type=int, default=2000)
    p.add_argument("--page-limit", type=int, default=50)
    p.add_argument("--disorder-policy", choices=["skip", "maxocc"], default="skip")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    return p


def main() -> None:
    args = build_parser().parse_args()
    script = Path(__file__).resolve().parent / "acquire_cif.py"
    if not script.exists():
        raise FileNotFoundError(f"Missing: {script}")

    sys.argv = [
        str(script),
        "--source", "optimade",
        "--out-dir", args.out_dir,
        "--optimade-base", args.optimade_base,
        "--optimade-filter", args.optimade_filter,
        "--max-structures", str(args.max_structures),
        "--page-limit", str(args.page_limit),
        "--disorder-policy", args.disorder_policy,
        "--seed", str(args.seed),
        "--workers", str(args.workers),
    ]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
