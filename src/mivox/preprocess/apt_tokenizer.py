# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms


@dataclass(frozen=True)
class APTSpec:
    box_length: float = 14.5  # L
    voxel_size: float = 0.5   # Box
    nmax: int = 550
    empty_ratio: float = 0.5
    jitter_std: float = 0.0
    rotation: str = "discrete"  # "discrete" | "random"
    center_mode: str = "random" # "random" | "all" | "oxygen"

    # fixed special tokens
    pad_z: int = 120
    mask_z: int = 121
    empty_z: int = 0

    def grid_size(self) -> int:
        # MUST be derived; no hardcode
        return int(round(self.box_length / self.voxel_size))

    def pad_token(self) -> np.ndarray:
        N = self.grid_size()
        return np.array([self.pad_z, N, N, N], dtype=np.uint8)

    def mask_token(self) -> np.ndarray:
        N = self.grid_size()
        return np.array([self.mask_z, N, N, N], dtype=np.uint8)


def _rotation_matrix_z(theta: float) -> np.ndarray:
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def _apply_rotation(positions: np.ndarray, rotation: str, rng: np.random.RandomState) -> Tuple[np.ndarray, Dict]:
    if rotation == "discrete":
        k = int(rng.randint(0, 4))  # 0,1,2,3
        theta = (np.pi / 2.0) * k
        R = _rotation_matrix_z(theta)
        return positions @ R.T, {"mode": "discrete_z", "k": k, "theta": float(theta)}
    elif rotation == "random":
        # Continuous rotation around z (no extra deps)
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        R = _rotation_matrix_z(theta)
        return positions @ R.T, {"mode": "random_z", "theta": float(theta)}
    else:
        raise ValueError(f"Unknown rotation={rotation}. Use discrete|random.")


def _choose_center_index(atoms: Atoms, center_mode: str, rng: np.random.RandomState) -> Tuple[int, Dict]:
    numbers = atoms.get_atomic_numbers()
    n = len(numbers)
    if n == 0:
        raise ValueError("No atoms in structure.")

    if center_mode == "random":
        idx = int(rng.randint(0, n))
        return idx, {"center_mode": "random", "fallback": False}
    elif center_mode == "all":
        # In tokenizer we still pick one center per sample; enumeration is handled in dataset builder if needed.
        idx = int(rng.randint(0, n))
        return idx, {"center_mode": "all(random_pick)", "fallback": False}
    elif center_mode == "oxygen":
        oxygen = np.where(numbers == 8)[0]
        if len(oxygen) > 0:
            idx = int(oxygen[int(rng.randint(0, len(oxygen)))])
            return idx, {"center_mode": "oxygen", "fallback": False}
        # fallback strategy (required): use random center
        idx = int(rng.randint(0, n))
        return idx, {"center_mode": "oxygen->random_fallback", "fallback": True}
    else:
        raise ValueError(f"Unknown center_mode={center_mode}. Use random|all|oxygen.")


def _make_supercell_around_origin(atoms: Atoms, box_length: float) -> Atoms:
    """
    Best-effort PBC handling:
    - If atoms has pbc and a valid cell, repeat to cover [-L/2, L/2) around origin.
    - We create repeats and shift so that negative/positive images exist around origin.
    """
    a = atoms.cell.lengths()
    if a is None or np.any(np.asarray(a) <= 1e-8):
        return atoms
    if not np.any(atoms.get_pbc()):
        return atoms

    # repeat counts per axis, at least 1
    # +2 margin is conservative
    rx = max(1, int(np.ceil(box_length / float(a[0]))) + 2)
    ry = max(1, int(np.ceil(box_length / float(a[1]))) + 2)
    rz = max(1, int(np.ceil(box_length / float(a[2]))) + 2)

    # shift before repeat so that origin is near the center of the supercell
    shift = -(rx // 2) * atoms.cell[0] -(ry // 2) * atoms.cell[1] -(rz // 2) * atoms.cell[2]
    tmp = atoms.copy()
    tmp.translate(shift)

    sup = tmp.repeat((rx, ry, rz))
    return sup


def _crop_positions(numbers: np.ndarray, positions: np.ndarray, L: float) -> Tuple[np.ndarray, np.ndarray]:
    half = L / 2.0
    mask = np.all((positions >= -half) & (positions < half), axis=1)
    return numbers[mask], positions[mask]


def _voxelize(numbers: np.ndarray, positions: np.ndarray, spec: APTSpec) -> Tuple[List[Tuple[int,int,int,int]], Dict]:
    """
    Convert atoms inside crop box to (Z,nx,ny,nz) tokens with collision resolution.
    Default collision rule: keep atom closest to origin.
    """
    N = spec.grid_size()
    L = spec.box_length
    Box = spec.voxel_size

    half = L / 2.0

    # shift to [0, L) then floor
    shifted = positions + half
    coords_f = np.floor(shifted / Box).astype(np.int64)

    # range check
    in_range = np.all((coords_f >= 0) & (coords_f < N), axis=1)
    coords_f = coords_f[in_range]
    nums = numbers[in_range]
    pos = positions[in_range]

    collisions = 0
    chosen: Dict[Tuple[int,int,int], Tuple[int, float]] = {}
    # map voxel -> (index in final list, dist2)
    final: List[Tuple[int,int,int,int]] = []
    d2_list: List[float] = []

    for z, (nx, ny, nz), p in zip(nums, coords_f, pos):
        key = (int(nx), int(ny), int(nz))
        d2 = float(p[0]*p[0] + p[1]*p[1] + p[2]*p[2])

        if key not in chosen:
            chosen[key] = (len(final), d2)
            final.append((int(z), int(nx), int(ny), int(nz)))
            d2_list.append(d2)
        else:
            collisions += 1
            idx_existing, d2_existing = chosen[key]
            if d2 < d2_existing:
                # replace with closer atom
                final[idx_existing] = (int(z), int(nx), int(ny), int(nz))
                d2_list[idx_existing] = d2
                chosen[key] = (idx_existing, d2)

    stats = {
        "n_real_after_crop": int(len(nums)),
        "n_real_after_voxel": int(len(final)),
        "collisions": int(collisions),
    }
    # store d2 list for later sorting
    stats["_d2_list"] = d2_list
    return final, stats


def _add_empty_atoms(tokens: List[Tuple[int,int,int,int]], spec: APTSpec, rng: np.random.RandomState) -> Tuple[List[Tuple[int,int,int,int]], Dict]:
    N = spec.grid_size()

    # Occupied voxels
    occ = set((nx, ny, nz) for (_, nx, ny, nz) in tokens)

    real = [t for t in tokens if t[0] != spec.empty_z]
    n_real = len(real)

    target = int(round(n_real * float(spec.empty_ratio)))
    if target <= 0 or n_real == 0:
        return tokens, {"n_empty_added": 0, "n_empty_target": int(target), "empty_trials": 0}

    dirs = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    max_trials = max(100, target * 30)

    added = 0
    trials = 0
    out = list(tokens)

    while added < target and trials < max_trials:
        trials += 1
        z, nx, ny, nz = real[int(rng.randint(0, n_real))]
        dx, dy, dz = dirs[int(rng.randint(0, 6))]
        cx, cy, cz = nx + dx, ny + dy, nz + dz
        if not (0 <= cx < N and 0 <= cy < N and 0 <= cz < N):
            continue
        if (cx, cy, cz) in occ:
            continue
        out.append((spec.empty_z, int(cx), int(cy), int(cz)))
        occ.add((cx, cy, cz))
        added += 1

    return out, {"n_empty_added": int(added), "n_empty_target": int(target), "empty_trials": int(trials)}


def tokenize_one(atoms: Atoms, spec: APTSpec, seed: int) -> Tuple[np.ndarray, Dict]:
    """
    Full pipeline for 1 sample:
      choose center -> translate -> supercell repeat (best-effort) -> rotate -> jitter -> crop -> voxelize -> add empty
      -> sort by center distance -> trim/pad to NMAX

    Returns:
      tokens_u8: (NMAX,4) uint8
      stats: dict
    """
    # RandomState requires 0 <= seed <= 2**32 - 1.
    # Fold any python int into uint32 deterministically.
    seed_u32 = int(np.uint32(seed))
    rng = np.random.RandomState(seed_u32)

    # choose center on original atoms
    center_idx, center_info = _choose_center_index(atoms, spec.center_mode, rng)
    positions = atoms.get_positions().astype(np.float64, copy=True)
    numbers = atoms.get_atomic_numbers().astype(np.int64, copy=False)

    center_pos = positions[center_idx].copy()
    positions -= center_pos

    tmp = atoms.copy()
    tmp.set_positions(positions)

    # PBC / supercell
    tmp = _make_supercell_around_origin(tmp, spec.box_length)

    # rotate
    pos = tmp.get_positions().astype(np.float64, copy=True)
    pos, rot_info = _apply_rotation(pos, spec.rotation, rng)

    # jitter
    if float(spec.jitter_std) > 0.0:
        pos = pos + rng.normal(loc=0.0, scale=float(spec.jitter_std), size=pos.shape)

    nums = tmp.get_atomic_numbers().astype(np.int64, copy=False)

    # crop
    nums_c, pos_c = _crop_positions(nums, pos, spec.box_length)

    # voxelize + collisions
    tokens, vstats = _voxelize(nums_c, pos_c, spec)
    d2_list = vstats.pop("_d2_list")

    # empty atoms
    tokens2, estats = _add_empty_atoms(tokens, spec, rng)

    # build distance list (empty tokens: use voxel center distance approx)
    N = spec.grid_size()
    L = spec.box_length
    Box = spec.voxel_size
    half = L / 2.0

    d2_all: List[float] = []
    occ_map: Dict[Tuple[int,int,int], float] = {}
    # distances for real tokens already computed in d2_list aligned with original "tokens"
    # create a map for those
    for (t, d2) in zip(tokens, d2_list):
        _, nx, ny, nz = t
        occ_map[(nx, ny, nz)] = float(d2)

    for (z, nx, ny, nz) in tokens2:
        if z != spec.empty_z and (nx, ny, nz) in occ_map:
            d2_all.append(occ_map[(nx, ny, nz)])
        else:
            # approximate: voxel center coordinate in continuous space
            cx = (nx + 0.5) * Box - half
            cy = (ny + 0.5) * Box - half
            cz = (nz + 0.5) * Box - half
            d2_all.append(float(cx*cx + cy*cy + cz*cz))

    # sort by distance
    order = np.argsort(np.asarray(d2_all, dtype=np.float64))
    tokens_sorted = [tokens2[i] for i in order.tolist()]

    # trim/pad
    pad = spec.pad_token()
    out = np.empty((spec.nmax, 4), dtype=np.uint8)
    out[:] = pad[None, :]

    keep = min(spec.nmax, len(tokens_sorted))
    for i in range(keep):
        z, nx, ny, nz = tokens_sorted[i]
        out[i, 0] = np.uint8(z)
        out[i, 1] = np.uint8(nx)
        out[i, 2] = np.uint8(ny)
        out[i, 3] = np.uint8(nz)

    stats = {
        **center_info,
        "rotation_info": rot_info,
        "n_after_crop": int(len(nums_c)),
        "n_tokens_real": int(vstats.get("n_real_after_voxel", 0)),
        "collisions": int(vstats.get("collisions", 0)),
        **estats,
        "n_tokens_total_before_pad": int(len(tokens_sorted)),
        "n_kept": int(keep),
        "N": int(N),
    }
    return out, stats
