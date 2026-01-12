from __future__ import annotations

from typing import Any, Dict, List, Sequence, Set, Tuple

Pos = Tuple[int, int, int]


def _dist2(a: Pos, b: Pos) -> int:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def is_nonconflicting(pos: Pos, occupied: Set[Pos], *, min_dist_vox: float) -> bool:
    """
    Return True iff pos is at least min_dist_vox away (Euclidean) from all occupied positions.
    - min_dist_vox <= 0: always nonconflicting
    - condition: dist(pos, q) >= min_dist_vox for all q in occupied
    """
    if min_dist_vox <= 0:
        return True
    thr2 = float(min_dist_vox) * float(min_dist_vox)
    for q in occupied:
        if _dist2(pos, q) < thr2:
            return False
    return True


def greedy_select_nonconflicting(
    ordered_candidates: Sequence[Dict[str, Any]],
    occupied_initial: Set[Pos],
    *,
    n_add: int,
    min_dist_vox: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    G7: Greedy sequential selection.
    - ordered_candidates: sorted by (-score, pos lexicographic) etc.
    - occupied_initial: occupied set before this step
    - n_add: number of placements to commit in this step (max)
    - min_dist_vox: minimum Euclidean distance constraint (voxels)

    Returns:
      selected: list of candidate dicts chosen
      rejected: list of {"pos":..., "reason":...} for debug
    """
    n = int(n_add)
    if n <= 0:
        return [], []

    occupied_step = set(occupied_initial)
    selected: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for ci in ordered_candidates:
        pos = tuple(ci["pos"])
        pos = (int(pos[0]), int(pos[1]), int(pos[2]))

        if pos in occupied_step:
            rejected.append({"pos": list(pos), "reason": "already_occupied"})
            continue

        if not is_nonconflicting(pos, occupied_step, min_dist_vox=min_dist_vox):
            rejected.append({"pos": list(pos), "reason": "conflict_min_dist"})
            continue

        selected.append(ci)
        occupied_step.add(pos)

        if len(selected) >= n:
            break

    return selected, rejected
