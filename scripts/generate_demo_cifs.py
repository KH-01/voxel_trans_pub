#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate a small set of "ideal prototype" CIFs using ASE.

This is intended as a bootstrap path:
  ASE prototypes -> CIF -> APT tokenization (build_apt_dataset.py)

Example:
  python scripts/generate_demo_cifs.py --out-dir data/raw/demo/cif
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ase.build import bulk


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="data/raw/demo/cif")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) ZnS zincblende (cubic)
    zns_cubic = bulk("ZnS", "zincblende", a=5.41)
    zns_cubic.write(str(out_dir / "ZnS_zincblende.cif"))

    # 2) ZnS wurtzite (hex)
    zns_hex = bulk("ZnS", "wurtzite", a=3.82, c=6.26)
    zns_hex.write(str(out_dir / "ZnS_wurtzite.cif"))

    print(f"Wrote CIFs to: {out_dir}")
    for pth in sorted(out_dir.glob("*.cif")):
        print(" -", pth.name)


if __name__ == "__main__":
    main()
