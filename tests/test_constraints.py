from __future__ import annotations

from mivox.generation.constraints import filter_frontier_min_distance, resolve_min_dist_vox


def test_resolve_min_dist_vox_angstrom_overrides():
    md = resolve_min_dist_vox(min_voxel_dist=3.0, min_dist_angstrom=1.0, voxel_size=0.5)
    assert md == 2.0  # 1.0Å / 0.5Å = 2 vox


def test_filter_frontier_min_distance_removes_neighbors():
    occupied = {(0, 0, 0)}
    frontier = [
        (1, 0, 0),  # dist=1
        (0, 1, 0),  # dist=1
        (0, 0, 1),  # dist=1
        (2, 0, 0),  # dist=2
        (2, 1, 0),  # dist=sqrt(5)
    ]
    kept = filter_frontier_min_distance(frontier, occupied, min_dist_vox=2.0)
    assert (1, 0, 0) not in kept
    assert (0, 1, 0) not in kept
    assert (0, 0, 1) not in kept
    assert (2, 0, 0) in kept
    assert (2, 1, 0) in kept


def test_filter_frontier_min_distance_no_filter_when_nonpositive():
    occupied = {(0, 0, 0)}
    frontier = [(1, 0, 0), (2, 0, 0)]
    kept = filter_frontier_min_distance(frontier, occupied, min_dist_vox=0.0)
    assert kept == frontier
