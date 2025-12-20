import numpy as np
from ase import Atoms

from mivox.preprocess.apt_tokenizer import APTTokenizer


def test_apt_token_shape_dtype_and_pad_format():
    tokenizer = APTTokenizer(
        box_length=14.5,
        voxel_size=0.5,
        nmax=550,
        empty_ratio=0.5,
        rotation="discrete",
        jitter_std=0.0,
        seed=0,
    )

    # Minimal synthetic structure (no CIF dependency)
    # Put oxygen at origin as center; add one neighbor
    atoms = Atoms(
        symbols=["O", "Ti"],
        positions=[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, True],
    )

    sample = tokenizer.tokenize(atoms, center_atom_idx=0)

    assert isinstance(sample, np.ndarray)
    assert sample.shape == (tokenizer.nmax, 4)
    assert sample.dtype == np.uint8

    N = tokenizer.grid_size
    z = sample[:, 0]
    coords = sample[:, 1:]

    # PAD format must be (Z=120, nx=ny=nz=N)
    pad_mask = z == tokenizer.pad_z
    assert np.all(coords[pad_mask] == N)

    # Non-PAD coords must be within [0..N-1]
    non_pad = ~pad_mask
    if np.any(non_pad):
        assert np.all(coords[non_pad] >= 0)
        assert np.all(coords[non_pad] < N)

    # No token should have coordinates == N unless it is PAD/MASK.
    # (MASK is not produced by tokenizer, but rule should hold.)
    has_coordN = np.any(coords == N, axis=1)
    if np.any(has_coordN):
        assert np.all((z[has_coordN] == tokenizer.pad_z) | (z[has_coordN] == tokenizer.mask_z))
