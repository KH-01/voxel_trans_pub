from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

CoordToken = Tuple[int, int, int, int]  # (Z, nx, ny, nz)


def canonicalize_placed(
    placed: Sequence[CoordToken],
) -> List[CoordToken]:
    """
    Canonical order for placed (real atom) tokens:
      - lexicographic by (nx, ny, nz)
      - tie-break by Z

    Input/Output tokens are 4-tuples: (Z, nx, ny, nz).
    """
    return sorted(placed, key=lambda t: (int(t[1]), int(t[2]), int(t[3]), int(t[0])))


def canonicalize_token_sequence(
    tokens: Sequence[Sequence[int]],
    *,
    pad_z: int = 120,
    mask_z: int = 121,
    empty_z: int = 0,
) -> List[CoordToken]:
    """
    Canonicalize a full APT token sequence (length preserved).

    Rules:
      - real atoms (Z not in {PAD,MASK,EMPTY}) are sorted by (nx,ny,nz,Z)
      - specials (MASK/EMPTY/others) are kept in original relative order after real atoms
      - PAD tokens are moved to the very end

    This is the "generation-side" canonicalization.
    """
    real: List[CoordToken] = []
    special: List[CoordToken] = []
    pad: List[CoordToken] = []

    for t in tokens:
        z, x, y, zc = int(t[0]), int(t[1]), int(t[2]), int(t[3])
        tup: CoordToken = (z, x, y, zc)
        if z == pad_z:
            pad.append(tup)
        elif z in (mask_z, empty_z):
            special.append(tup)
        else:
            real.append(tup)

    real = canonicalize_placed(real)
    return real + special + pad
