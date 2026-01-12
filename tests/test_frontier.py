from mivox.generation.frontier import generate_frontier_6n, generate_frontier_manhattan


def test_generate_frontier_6n_basic():
    occupied = {(1, 1, 1)}
    frontier = generate_frontier_6n(occupied, grid_size=5)
    assert (2, 1, 1) in frontier
    assert (0, 1, 1) in frontier
    assert (1, 2, 1) in frontier
    assert (1, 0, 1) in frontier
    assert (1, 1, 2) in frontier
    assert (1, 1, 0) in frontier
    assert (1, 1, 1) not in frontier


def test_generate_frontier_6n_bounds_and_no_occupied():
    occupied = {(0, 0, 0)}
    frontier = generate_frontier_6n(occupied, grid_size=3)
    assert (0, 0, 0) not in frontier
    # bounds safe
    assert (-1, 0, 0) not in frontier
    assert (0, -1, 0) not in frontier
    assert (0, 0, -1) not in frontier
    # in bounds
    assert (1, 0, 0) in frontier
    assert (0, 1, 0) in frontier
    assert (0, 0, 1) in frontier


def test_generate_frontier_manhattan_hop2_contains_distance2_points():
    occupied = {(2, 2, 2)}
    frontier = generate_frontier_manhattan(occupied, grid_size=10, hop=2)
    # axis distance 2
    assert (4, 2, 2) in frontier
    assert (0, 2, 2) in frontier
    assert (2, 4, 2) in frontier
    assert (2, 0, 2) in frontier
    assert (2, 2, 4) in frontier
    assert (2, 2, 0) in frontier
    # occupied not included
    assert (2, 2, 2) not in frontier
