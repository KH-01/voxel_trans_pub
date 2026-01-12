from __future__ import annotations

import random

from mivox.generation.canonicalize import canonicalize_placed, canonicalize_token_sequence


def test_canonicalize_placed_is_deterministic():
    placed = [
        (30, 3, 3, 14),
        (16, 3, 3, 13),
        (16, 3, 3, 9),
        (30, 3, 3, 12),
        (16, 3, 3, 10),
    ]
    expected = canonicalize_placed(placed)

    for _ in range(20):
        tmp = placed[:]
        random.shuffle(tmp)
        assert canonicalize_placed(tmp) == expected


def test_canonicalize_token_sequence_moves_pad_to_end_and_sorts_real():
    PAD = 120
    MASK = 121
    EMPTY = 0

    # Mixed order: real, pad, special
    seq = [
        [PAD, 0, 0, 0],
        [16, 3, 3, 10],
        [MASK, 1, 1, 1],
        [30, 3, 3, 12],
        [EMPTY, 2, 2, 2],
        [16, 3, 3, 9],
        [PAD, 0, 0, 0],
    ]

    out = canonicalize_token_sequence(seq, pad_z=PAD, mask_z=MASK, empty_z=EMPTY)

    # Real atoms should be sorted by (x,y,z,Z)
    reals = [t for t in out if t[0] not in (PAD, MASK, EMPTY)]
    assert reals == canonicalize_placed(reals)

    # Pads at end
    pads = [t for t in out if t[0] == PAD]
    assert out[-len(pads) :] == pads
