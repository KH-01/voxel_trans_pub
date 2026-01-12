from __future__ import annotations

from typing import Iterable, List, Sequence, Set, Tuple

Pos = Tuple[int, int, int]


def occupied_from_tokens(
    tokens_b1t4,
    *,
    pad_z: int,
    mask_z: int,
    empty_z: int,
) -> Set[Pos]:
    """
    Extract occupied voxel positions from token array (B, T, 4) where token is [Z, x, y, z].
    Ignore PAD/MASK/EMPTY.
    """
    occ: Set[Pos] = set()
    # Accept torch.Tensor or np.ndarray; only rely on .tolist()
    if hasattr(tokens_b1t4, "tolist"):
        arr = tokens_b1t4.tolist()
    else:
        arr = list(tokens_b1t4)

    if len(arr) == 0:
        return occ

    # If (T,4), wrap as batch=1
    if isinstance(arr[0][0], (int, float)):
        arr = [arr]

    for t in arr[0]:
        Z, x, y, zc = int(t[0]), int(t[1]), int(t[2]), int(t[3])
        if Z in (pad_z, mask_z, empty_z):
            continue
        occ.add((x, y, zc))
    return occ


def _in_bounds(p: Pos, grid_size: int) -> bool:
    x, y, zc = p
    return (0 <= x < grid_size) and (0 <= y < grid_size) and (0 <= zc < grid_size)


def generate_frontier_6n(occupied: Set[Pos], grid_size: int) -> List[Pos]:
    """
    G2-1: 6-neighborhood frontier (axis-aligned, manhattan distance == 1).
    Deterministic (sorted) output.
    """
    if not occupied:
        return []

    cand: Set[Pos] = set()
    offsets = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for (x, y, zc) in occupied:
        for (dx, dy, dz) in offsets:
            p = (x + dx, y + dy, zc + dz)
            if p in occupied:
                continue
            if _in_bounds(p, grid_size):
                cand.add(p)
    return sorted(cand)


def generate_frontier_manhattan(occupied: Set[Pos], grid_size: int, *, hop: int = 1) -> List[Pos]:
    """
    G2-2 (minimal): frontier candidate enumeration within manhattan distance <= hop from any occupied voxel.
    - hop=1 includes (±1,0,0) etc (and also includes all |dx|+|dy|+|dz|=1)
    - hop=2 includes (±2,0,0), (±1,±1,0), etc.

    Notes:
      - Output is deterministic (sorted).
      - This is not "shell only"; it's a ball excluding (0,0,0). Filtering by constraints happens later.
    """
    if not occupied:
        return []
    h = int(hop)
    if h <= 0:
        return []

    cand: Set[Pos] = set()
    for (x, y, zc) in occupied:
        for dx in range(-h, h + 1):
            for dy in range(-h, h + 1):
                for dz in range(-h, h + 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    if abs(dx) + abs(dy) + abs(dz) > h:
                        continue
                    p = (x + dx, y + dy, zc + dz)
                    if p in occupied:
                        continue
                    if _in_bounds(p, grid_size):
                        cand.add(p)
    return sorted(cand)
