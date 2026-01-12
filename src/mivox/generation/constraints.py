from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple


Pos = Tuple[int, int, int]


def resolve_min_dist_vox(
    *,
    min_voxel_dist: float,
    min_dist_angstrom: float,
    voxel_size: float,
) -> float:
    """
    min distance threshold in voxel units.

    Priority:
      - if min_dist_angstrom > 0: use it (converted to voxels)
      - else: use min_voxel_dist
    """
    if min_dist_angstrom and min_dist_angstrom > 0:
        if voxel_size <= 0:
            raise ValueError(f"voxel_size must be > 0, got {voxel_size}")
        return float(min_dist_angstrom) / float(voxel_size)
    return float(min_voxel_dist)


def filter_frontier_min_distance(
    frontier: Sequence[Pos],
    occupied: Iterable[Pos],
    *,
    min_dist_vox: float,
) -> List[Pos]:
    """
    G6-1: frontier の前段フィルタ（最小版）

    Keep pos if its Euclidean distance to all occupied points is >= min_dist_vox.
    Uses squared distance to avoid sqrt.

    Notes:
      - min_dist_vox <= 0: no filtering
      - Complexity: O(|frontier| * |occupied|) (OK for frontier_limit~O(1e2), nmax~O(1e3))
    """
    md = float(min_dist_vox)
    if md <= 0:
        return list(frontier)

    occ = list(occupied)
    if len(occ) == 0:
        return list(frontier)

    md2 = md * md
    kept: List[Pos] = []
    for (x, y, z) in frontier:
        ok = True
        for (ox, oy, oz) in occ:
            dx = x - ox
            dy = y - oy
            dz = z - oz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < md2:
                ok = False
                break
        if ok:
            kept.append((x, y, z))
    return kept
