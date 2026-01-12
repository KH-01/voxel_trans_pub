import numpy as np

from mivox.generation.export import ExportConfig, tokens_to_cartesian


def test_tokens_to_cartesian_centered_voxel_centers():
    # grid_size=29, voxel=0.5 => L=14.5, L/2=7.25
    # coord 0 => (0.5)*0.5 - 7.25 = 0.25 - 7.25 = -7.0
    cfg = ExportConfig(voxel_size=0.5, grid_size=29, center=True, use_voxel_centers=True, pad_z=120, mask_z=121, empty_z=0)
    tokens = [
        (120, 0, 0, 0),  # PAD -> filtered
        (0, 0, 0, 0),    # EMPTY -> filtered
        (28, 0, 0, 0),   # Ni at corner
        (12, 28, 28, 28) # Mg (?) at opposite corner
    ]
    Z, pos = tokens_to_cartesian(tokens, cfg)

    assert Z.tolist() == [28, 12]
    assert pos.shape == (2, 3)

    np.testing.assert_allclose(pos[0], np.array([-7.0, -7.0, -7.0]), atol=1e-8)
    np.testing.assert_allclose(pos[1], np.array([+7.0, +7.0, +7.0]), atol=1e-8)


def test_tokens_to_cartesian_noncentered_voxel_centers():
    # non-centered: coord 0 => 0.25
    cfg = ExportConfig(voxel_size=0.5, grid_size=29, center=False, use_voxel_centers=True, pad_z=120, mask_z=121, empty_z=0)
    tokens = [(28, 0, 0, 0)]
    Z, pos = tokens_to_cartesian(tokens, cfg)

    assert Z.tolist() == [28]
    np.testing.assert_allclose(pos[0], np.array([0.25, 0.25, 0.25]), atol=1e-8)
