#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate a "prototype CIF zoo" using ASE, and optionally augment by (center atom) x (rotation).

Default:
  python scripts/generate_demo_cifs.py --out-dir data/raw/demo/cif

With augmentation:
  python scripts/generate_demo_cifs.py --out-dir data/raw/demo/cif --augment \
    --center-mode all --max-centers 0 --rot-angles 0 90 180 270 --rot-axis z --seed 0

What you get:
- Base CIFs (prototypes): e.g., Si_diamond.cif, Cu_fcc.cif, Fe_bcc.cif, Mg_hcp.cif, NaCl_rocksalt.cif, ...
- (Optional) Augmented CIFs derived from each base:
    BaseName__c###_Z###__r{axis}{deg}.cif

Important:
- Augmented CIFs are derived from the same base prototype; if you do CIF-level split,
  group by base_name (stem before '__') to avoid leakage.

Outputs:
- demo_manifest.json: list of generated base/augmented files and parameters.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import read as ase_read


# -------------------------
# Config
# -------------------------
@dataclass
class AugmentConfig:
    augment: bool
    center_mode: str          # random|all|oxygen
    max_centers: int          # 0 means all (for all/oxygen); for random, 0->1
    rot_axis: str             # x|y|z
    rot_angles: List[int]     # degrees
    seed: int


# -------------------------
# Helpers
# -------------------------
def _safe_name(s: str) -> str:
    out = []
    for ch in str(s):
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        else:
            out.append("_")
    name = "".join(out).strip("_")
    return name or "item"


def _choose_centers(atoms: Atoms, center_mode: str, max_centers: int, rng: np.random.RandomState) -> List[int]:
    Z = atoms.get_atomic_numbers()
    n = len(Z)
    if n == 0:
        return []

    if center_mode == "all":
        centers = list(range(n))
        if max_centers and max_centers > 0:
            rng.shuffle(centers)
            centers = centers[: int(max_centers)]
        return centers

    if center_mode == "oxygen":
        centers = [int(i) for i in np.where(np.asarray(Z) == 8)[0].tolist()]
        if max_centers and max_centers > 0:
            rng.shuffle(centers)
            centers = centers[: int(max_centers)]
        return centers

    if center_mode == "random":
        k = int(max_centers) if (max_centers and max_centers > 0) else 1
        k = max(1, min(k, n))
        centers = list(range(n))
        rng.shuffle(centers)
        return centers[:k]

    raise ValueError(f"Unknown center_mode={center_mode}. Use random|all|oxygen.")


def _shift_center_to_cell_center(atoms: Atoms, center_idx: int) -> Atoms:
    """
    Move the chosen center atom to fractional coordinate (0.5,0.5,0.5),
    wrap into the cell. This keeps periodic representation consistent.
    """
    a = atoms.copy()
    frac = a.get_scaled_positions(wrap=True)
    if frac.shape[0] == 0:
        return a
    delta = np.array([0.5, 0.5, 0.5], dtype=float) - frac[int(center_idx)]
    a.set_scaled_positions(frac + delta[None, :])
    a.wrap()
    return a


def _rotate_atoms(atoms: Atoms, axis: str, angle_deg: int) -> Atoms:
    """
    Rotate positions AND cell around given axis by angle_deg degrees.
    """
    a = atoms.copy()
    a.rotate(float(angle_deg), axis, rotate_cell=True)
    a.wrap()
    return a


def _write_atoms(out_dir: Path, name: str, atoms: Atoms) -> Path:
    p = out_dir / f"{_safe_name(name)}.cif"
    atoms.write(str(p))
    return p


def _prototype_zoo() -> List[Tuple[str, Atoms]]:
    """
    Return a list of (base_name, Atoms) prototypes.
    You can extend this list safely.
    """
    items: List[Tuple[str, Atoms]] = []

    # --- Diamond (cubic) ---
    # Si diamond: classic
    items.append(("Si_diamond", bulk("Si", "diamond", a=5.43)))
    # C diamond (optional)
    items.append(("C_diamond", bulk("C", "diamond", a=3.57)))

    # --- FCC (cubic) ---
    items.append(("Cu_fcc", bulk("Cu", "fcc", a=3.61)))
    items.append(("Al_fcc", bulk("Al", "fcc", a=4.05)))
    items.append(("Ni_fcc", bulk("Ni", "fcc", a=3.52)))

    # --- BCC (cubic) ---
    items.append(("Fe_bcc", bulk("Fe", "bcc", a=2.87)))
    items.append(("W_bcc", bulk("W", "bcc", a=3.16)))

    # --- HCP (hex) ---
    # Mg hcp: a~3.21, c/a~1.624 => c~5.21
    items.append(("Mg_hcp", bulk("Mg", "hcp", a=3.21, c=5.21)))
    # Ti hcp: a~2.95, c~4.68
    items.append(("Ti_hcp", bulk("Ti", "hcp", a=2.95, c=4.68)))

    # --- Rocksalt (NaCl-type) ---
    items.append(("NaCl_rocksalt", bulk("NaCl", "rocksalt", a=5.64)))
    items.append(("MgO_rocksalt", bulk("MgO", "rocksalt", a=4.21)))

    # --- ZnS prototypes (as you already used) ---
    items.append(("ZnS_zincblende", bulk("ZnS", "zincblende", a=5.41)))
    items.append(("ZnS_wurtzite", bulk("ZnS", "wurtzite", a=3.82, c=6.26)))

    return items


# -------------------------
# Main
# -------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="data/raw/demo/cif")

    # augmentation options (optional)
    p.add_argument("--augment", action="store_true", help="augment by center x rotation")
    p.add_argument("--center-mode", type=str, choices=["random", "all", "oxygen"], default="random")
    p.add_argument("--max-centers", type=int, default=0,
                   help="centers per structure. 0 means all (for all/oxygen) or 1 (for random).")
    p.add_argument("--rot-axis", type=str, choices=["x", "y", "z"], default="z")
    p.add_argument("--rot-angles", type=int, nargs="+", default=[0, 90, 180, 270])
    p.add_argument("--seed", type=int, default=0)

    # control which families to include (defaults are ON for convenience)
    p.add_argument("--no-diamond", action="store_true", help="exclude diamond family")
    p.add_argument("--no-fcc", action="store_true", help="exclude fcc family")
    p.add_argument("--no-bcc", action="store_true", help="exclude bcc family")
    p.add_argument("--no-hcp", action="store_true", help="exclude hcp family")
    p.add_argument("--no-rocksalt", action="store_true", help="exclude rocksalt family")
    p.add_argument("--no-zns", action="store_true", help="exclude ZnS prototypes")

    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(int(args.seed))

    cfg = AugmentConfig(
        augment=bool(args.augment),
        center_mode=str(args.center_mode),
        max_centers=int(args.max_centers),
        rot_axis=str(args.rot_axis),
        rot_angles=[int(a) for a in args.rot_angles],
        seed=int(args.seed),
    )

    # Build prototype list and apply filters
    zoo = _prototype_zoo()

    def family_of(name: str) -> str:
        if name.endswith("_diamond"):
            return "diamond"
        if name.endswith("_fcc"):
            return "fcc"
        if name.endswith("_bcc"):
            return "bcc"
        if name.endswith("_hcp"):
            return "hcp"
        if name.endswith("_rocksalt"):
            return "rocksalt"
        if name.startswith("ZnS_"):
            return "zns"
        return "other"

    enabled = {
        "diamond": not bool(args.no_diamond),
        "fcc": not bool(args.no_fcc),
        "bcc": not bool(args.no_bcc),
        "hcp": not bool(args.no_hcp),
        "rocksalt": not bool(args.no_rocksalt),
        "zns": not bool(args.no_zns),
        "other": True,
    }

    zoo2: List[Tuple[str, Atoms]] = []
    for nm, at in zoo:
        fam = family_of(nm)
        if enabled.get(fam, True):
            zoo2.append((nm, at))

    # Write base CIFs
    base_paths: List[Path] = []
    for base_name, atoms in zoo2:
        pth = _write_atoms(out_dir, base_name, atoms)
        base_paths.append(pth)

    print(f"Wrote base CIFs to: {out_dir}")
    for pth in sorted(base_paths):
        print(" -", pth.name)

    manifest: Dict[str, object] = {
        "out_dir": str(out_dir),
        "augment_config": asdict(cfg),
        "enabled_families": enabled,
        "base_files": [p.name for p in base_paths],
        "augmented_files": [],
        "note": (
            "If you generate augmented CIFs (files with '__'), "
            "you should do CIF-level split grouped by base_name (stem before '__') to avoid leakage."
        ),
    }

    if not cfg.augment:
        with open(out_dir / "demo_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        return

    # Augment each base
    augmented: List[Dict[str, object]] = []
    n_written = 0

    for base_path in base_paths:
        atoms = ase_read(str(base_path))
        base_stem = base_path.stem
        Z = atoms.get_atomic_numbers()

        centers = _choose_centers(atoms, cfg.center_mode, cfg.max_centers, rng)
        if len(centers) == 0:
            continue

        for cidx in centers:
            cz = int(Z[int(cidx)])
            a0 = _shift_center_to_cell_center(atoms, int(cidx))

            for ang in cfg.rot_angles:
                a1 = _rotate_atoms(a0, cfg.rot_axis, int(ang))
                fn = f"{base_stem}__c{int(cidx):03d}_Z{cz:03d}__r{cfg.rot_axis}{int(ang):03d}"
                out_path = out_dir / f"{fn}.cif"
                if not out_path.exists():
                    a1.write(str(out_path))
                    n_written += 1

                augmented.append({
                    "base_file": base_path.name,
                    "base_name": base_stem,
                    "center_index": int(cidx),
                    "center_Z": cz,
                    "rot_axis": cfg.rot_axis,
                    "rot_angle_deg": int(ang),
                    "file": out_path.name,
                })

    manifest["augmented_files"] = augmented
    manifest["num_augmented_written"] = int(n_written)

    with open(out_dir / "demo_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"Augmentation done. New CIFs written: {n_written}")
    if augmented:
        print("Example augmented files:")
        for rec in augmented[:10]:
            print(" -", rec["file"])


if __name__ == "__main__":
    main()
