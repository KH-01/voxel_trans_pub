#!/usr/bin/env python3
# scripts/generation/generate_apt_seeded.py
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    root = Path(__file__).resolve().parents[2]  # repo root (voxel_trans)
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def main() -> None:
    _ensure_src_on_path()

    parser = argparse.ArgumentParser(
        description="Seeded wrapper for scripts/generation/generate_apt.py (G9 reproducibility)."
    )
    parser.add_argument("--seed", type=int, default=0, help="Global RNG seed.")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Force deterministic algorithms where possible (may reduce performance).",
    )

    # Parse wrapper args; forward everything else to generate_apt.py
    args, forward = parser.parse_known_args()

    from mivox.generation.seed import seed_everything  # noqa: E402

    seed_everything(args.seed, deterministic=args.deterministic)

    # Forward to the original script
    root = Path(__file__).resolve().parents[2]
    target = root / "scripts" / "generation" / "generate_apt.py"

    # Ensure sys.argv looks like the target script was called directly
    sys.argv = [str(target)] + forward

    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
