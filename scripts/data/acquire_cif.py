#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Acquire CIF files into a single directory.

Modes:
  --source local
    Copy *.cif and inflate *.cif.gz from an existing directory into --out-dir.

  --source optimade
    Query an OPTIMADE endpoint and write CIF using ASE.
    NOTE: this mode requires `requests`. We import it lazily to avoid errors
          when user only needs local mode.

Examples:
  # local collect
  python scripts/data/acquire_cif.py --source local --cif-dir data/raw/somewhere --out-dir data/raw/all_cif

  # OPTIMADE (3D crystals)
  python scripts/data/acquire_cif.py --source optimade --out-dir data/raw/mc3d/cif \
    --optimade-base https://optimade.materialscloud.org/main/mc3d-pbe-v1 \
    --optimade-filter 'nperiodic_dimensions=3' --max-structures 2000
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from ase import Atoms
from ase.data import atomic_numbers
from ase.io import write


def _mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _is_cif(path: Path) -> bool:
    return path.suffix.lower() == ".cif" or path.name.lower().endswith(".cif.gz")


def _ungzip_to(src_gz: Path, dst_cif: Path) -> None:
    with gzip.open(src_gz, "rb") as f_in, open(dst_cif, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _safe_stem(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[^\w\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "item"


@dataclass
class OptimadeConfig:
    base_url: str
    optimade_filter: str
    page_limit: int
    max_structures: int
    timeout: float
    max_retries: int
    backoff_sec: float
    disorder_policy: str  # "skip" | "maxocc"
    user_agent: str


def acquire_local(cif_dir: Path, out_dir: Path) -> Dict[str, Any]:
    _mkdir(out_dir)
    if not cif_dir.exists():
        raise FileNotFoundError(f"--cif-dir not found: {cif_dir}")

    files = [p for p in cif_dir.rglob("*") if p.is_file() and _is_cif(p)]
    copied = 0
    inflated = 0

    for p in tqdm(files, desc="collect local CIFs"):
        if p.name.lower().endswith(".cif.gz"):
            dst = out_dir / p.name[:-3]
            if dst.exists() and dst.stat().st_size > 0:
                continue
            _ungzip_to(p, dst)
            inflated += 1
        else:
            dst = out_dir / p.name
            if dst.exists() and dst.stat().st_size > 0:
                continue
            shutil.copy2(p, dst)
            copied += 1

    produced = len(list(out_dir.glob("*.cif")))
    manifest = {
        "mode": "local",
        "src_dir": str(cif_dir),
        "out_dir": str(out_dir),
        "copied": copied,
        "inflated_cif_gz": inflated,
        "total_cifs_in_out_dir": produced,
        "time": _now_iso(),
    }
    with open(out_dir / "acquire_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def _rotationless_atoms_from_optimade_entry(entry: Dict[str, Any], disorder_policy: str) -> Atoms:
    attrs = entry["attributes"]

    lattice = np.asarray(attrs["lattice_vectors"], dtype=float)
    positions = np.asarray(attrs["cartesian_site_positions"], dtype=float)

    dim_types = attrs.get("dimension_types", [1, 1, 1])
    pbc = tuple(bool(x) for x in dim_types)

    species_list = attrs.get("species", [])
    species_map: Dict[str, Tuple[List[str], List[float]]] = {}
    for sp in species_list:
        nm = sp["name"]
        syms = sp.get("chemical_symbols", [])
        conc = sp.get("concentration", [1.0] * len(syms))
        species_map[nm] = (syms, conc)

    species_at_sites = attrs.get("species_at_sites", [])
    numbers: List[int] = []
    for nm in species_at_sites:
        if nm not in species_map:
            raise ValueError(f"unknown species name: {nm}")
        syms, conc = species_map[nm]
        if len(syms) == 0:
            raise ValueError("empty species chemical_symbols")
        # disorder
        if len(syms) > 1 or (len(conc) > 0 and max(conc) < 0.999):
            if disorder_policy == "skip":
                raise ValueError("disorder/partial-occupancy (policy=skip)")
            elif disorder_policy == "maxocc":
                k = int(np.argmax(np.asarray(conc, dtype=float)))
                syms = [syms[k]]
            else:
                raise ValueError(f"unknown disorder_policy={disorder_policy}")

        sym = syms[0]
        z = atomic_numbers.get(sym)
        if z is None:
            raise ValueError(f"unknown symbol: {sym}")
        numbers.append(int(z))

    return Atoms(numbers=numbers, positions=positions, cell=lattice, pbc=pbc)


def acquire_optimade(cfg: OptimadeConfig, out_dir: Path, seed: int, workers: int) -> Dict[str, Any]:
    # lazy import requests: avoids ModuleNotFoundError in local mode
    try:
        import requests  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "OPTIMADE mode requires `requests`. Install it via: pip install requests"
        ) from e

    _mkdir(out_dir)
    rng = random.Random(int(seed))

    base = cfg.base_url.rstrip("/")
    url = f"{base}/v1/structures"

    response_fields = ",".join(
        [
            "lattice_vectors",
            "cartesian_site_positions",
            "species",
            "species_at_sites",
            "dimension_types",
            "nperiodic_dimensions",
            "elements",
            "nsites",
        ]
    )

    session = requests.Session()
    session.headers.update({"User-Agent": cfg.user_agent})

    def safe_get(params: Dict[str, Any]) -> Dict[str, Any]:
        last = None
        for i in range(int(cfg.max_retries)):
            try:
                r = session.get(url, params=params, timeout=float(cfg.timeout))
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(float(cfg.backoff_sec) * (i + 1))
                    continue
                r.raise_for_status()
                return r.json()
            except Exception as ex:
                last = ex
                time.sleep(float(cfg.backoff_sec) * (i + 1))
        raise RuntimeError(f"OPTIMADE GET failed: last={last}")

    # fetch pages
    page_offset = 0
    written = 0
    skipped = 0
    failed = 0
    failures: List[Dict[str, str]] = []

    pbar = tqdm(total=int(cfg.max_structures), desc="optimade -> cif", unit="cif")

    while written + skipped + failed < int(cfg.max_structures):
        params = {
            "filter": cfg.optimade_filter,
            "page_limit": int(cfg.page_limit),
            "page_offset": int(page_offset),
            "response_fields": response_fields,
        }
        payload = safe_get(params)
        data = payload.get("data", [])
        if not data:
            break

        rng.shuffle(data)

        for entry in data:
            if written + skipped + failed >= int(cfg.max_structures):
                break
            sid = entry.get("id", "unknown")
            fn = f"optimade_{_safe_stem(sid)}.cif"
            path = out_dir / fn
            if path.exists() and path.stat().st_size > 0:
                skipped += 1
                pbar.update(1)
                continue
            try:
                atoms = _rotationless_atoms_from_optimade_entry(entry, cfg.disorder_policy)
                write(str(path), atoms, format="cif")
                written += 1
            except Exception as ex:
                failed += 1
                failures.append({"id": str(sid), "error": f"{type(ex).__name__}: {ex}"})
            pbar.update(1)

        page_offset += int(cfg.page_limit)

    pbar.close()

    produced = len(list(out_dir.glob("*.cif")))
    manifest = {
        "mode": "optimade",
        "out_dir": str(out_dir),
        "optimade_base": cfg.base_url,
        "optimade_filter": cfg.optimade_filter,
        "page_limit": int(cfg.page_limit),
        "max_structures": int(cfg.max_structures),
        "timeout": float(cfg.timeout),
        "disorder_policy": cfg.disorder_policy,
        "seed": int(seed),
        "workers": int(workers),
        "written": int(written),
        "skipped_existing": int(skipped),
        "failed": int(failed),
        "failures_preview": failures[:50],
        "total_cifs_in_out_dir": int(produced),
        "time": _now_iso(),
    }
    with open(out_dir / "acquire_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["local", "optimade"], required=True)
    p.add_argument("--out-dir", type=str, required=True)

    # local
    p.add_argument("--cif-dir", type=str, default=None)

    # optimade
    p.add_argument("--optimade-base", type=str, default="https://optimade.materialscloud.org/main/mc3d-pbe-v1")
    p.add_argument("--optimade-filter", type=str, default='nperiodic_dimensions=3')
    p.add_argument("--max-structures", type=int, default=2000)
    p.add_argument("--page-limit", type=int, default=50)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument("--backoff-sec", type=float, default=1.0)
    p.add_argument("--disorder-policy", choices=["skip", "maxocc"], default="skip")
    p.add_argument("--user-agent", type=str, default="apt-cif-acquirer/1.0")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)

    if args.source == "local":
        if args.cif_dir is None:
            raise SystemExit("--source local requires --cif-dir")
        manifest = acquire_local(Path(args.cif_dir), out_dir)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    cfg = OptimadeConfig(
        base_url=str(args.optimade_base),
        optimade_filter=str(args.optimade_filter),
        page_limit=int(args.page_limit),
        max_structures=int(args.max_structures),
        timeout=float(args.timeout),
        max_retries=int(args.max_retries),
        backoff_sec=float(args.backoff_sec),
        disorder_policy=str(args.disorder_policy),
        user_agent=str(args.user_agent),
    )
    manifest = acquire_optimade(cfg, out_dir, seed=int(args.seed), workers=int(args.workers))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
