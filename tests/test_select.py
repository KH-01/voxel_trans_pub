from mivox.generation.select import greedy_select_nonconflicting


def test_greedy_select_nonconflicting_respects_min_dist():
    # candidates are already ordered best->worst
    ordered = [
        {"pos": [0, 0, 0], "best_z": 10, "best_p": 0.9, "p_empty": 0.1},
        {"pos": [1, 0, 0], "best_z": 11, "best_p": 0.8, "p_empty": 0.1},  # too close if min_dist>=2
        {"pos": [2, 0, 0], "best_z": 12, "best_p": 0.7, "p_empty": 0.1},  # ok if min_dist=2 (dist=2)
        {"pos": [0, 3, 0], "best_z": 13, "best_p": 0.6, "p_empty": 0.1},
    ]
    occupied = set()

    selected, rejected = greedy_select_nonconflicting(ordered, occupied, n_add=3, min_dist_vox=2.0)

    sel_pos = [tuple(x["pos"]) for x in selected]
    assert (0, 0, 0) in sel_pos
    assert (1, 0, 0) not in sel_pos  # rejected by conflict
    assert (2, 0, 0) in sel_pos      # allowed (dist=2)
    assert (0, 3, 0) in sel_pos

    # ensure exactly 3 placements committed
    assert len(selected) == 3
    # ensure conflict was recorded
    assert any(r["reason"] == "conflict_min_dist" for r in rejected)
