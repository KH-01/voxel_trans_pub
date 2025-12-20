import torch

from mivox.models.apt_input import CrystalInputLayer


def test_apt_input_layer_forward_shape_and_padding_stability():
    B = 2
    NMAX = 550
    grid_size = 29
    d_model = 256
    pad_z = 120
    mask_z = 121

    # tokens: [B,NMAX,4] uint8
    tokens = torch.zeros((B, NMAX, 4), dtype=torch.uint8)
    tokens[..., 0] = pad_z
    tokens[..., 1:] = grid_size  # PAD coordinate is N

    # Insert a few non-PAD tokens + MASK
    tokens[0, 0] = torch.tensor([8, 14, 14, 14], dtype=torch.uint8)        # O at center-ish
    tokens[0, 1] = torch.tensor([mask_z, grid_size, grid_size, grid_size], dtype=torch.uint8)  # MASK token
    tokens[1, 0] = torch.tensor([26, 10, 10, 10], dtype=torch.uint8)       # Fe

    layer = CrystalInputLayer(
        max_element_z=118,
        grid_size=grid_size,
        d_model=d_model,
        pad_z_token=pad_z,
        mask_z_token=mask_z,
        coord_embed_dim=64,
    )

    out = layer(tokens)
    assert out.shape == (B, NMAX, d_model)
    assert torch.isfinite(out).all()

    # PAD positions should be stable (identical embedding vector across all PAD slots)
    pad_mask = tokens[..., 0] == pad_z  # [B,NMAX]
    pad_vec = out[pad_mask]  # [num_pad, d_model]
    if pad_vec.numel() > 0:
        ref = pad_vec[0].detach()
        assert torch.allclose(pad_vec, ref.expand_as(pad_vec), atol=1e-6)
