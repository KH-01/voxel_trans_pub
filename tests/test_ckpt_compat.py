"""
G1 minimal test:
- Can load a checkpoint with key normalization
- Can run one forward pass and get logits tensor

This test is opt-in via env vars to avoid hard-coding your model class.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import pytest
import torch

# Make sure "src/" is importable for pytest runs from repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mivox.models.ckpt_compat import forward_logits, load_state_dict_compat, make_src_key_padding_mask  # noqa: E402


def import_obj(spec: str):
    import importlib
    if ":" in spec:
        mod_name, attr = spec.split(":", 1)
    else:
        mod_name, attr = spec.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)


def filter_kwargs_for_init(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    import inspect
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    allowed = {k for k in params.keys() if k != "self"}
    return {k: v for k, v in kwargs.items() if k in allowed}


def _env_json(name: str, default: str = "{}") -> Dict[str, Any]:
    try:
        return json.loads(os.environ.get(name, default))
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Invalid JSON in env {name}") from e


@pytest.mark.skipif("APT_CKPT" not in os.environ or "APT_MODEL" not in os.environ, reason="Set APT_CKPT and APT_MODEL to run")
def test_ckpt_load_and_forward():
    ckpt = os.environ["APT_CKPT"]
    model_spec = os.environ["APT_MODEL"]
    kwargs = _env_json("APT_MODEL_KWARGS", "{}")

    # Defaults if missing
    nmax = int(kwargs.get("nmax", 550))
    pad_z = int(kwargs.get("pad_z", 120))
    mask_z = int(kwargs.get("mask_z", 121))
    coord_mask_value = int(kwargs.get("coord_mask_value", 29))

    ModelCls = import_obj(model_spec)
    model_kwargs_filtered = filter_kwargs_for_init(ModelCls, kwargs)
    model = ModelCls(**model_kwargs_filtered)
    model.eval()

    load_state_dict_compat(model, ckpt, map_location="cpu", strict=False, drop_unmatched=True, verbose=True)

    # Minimal tokens: [seed, MASK@pos, PAD...]
    tokens = torch.full((1, nmax, 4), fill_value=coord_mask_value, dtype=torch.long)
    tokens[:, :, 0] = pad_z
    tokens[0, 0] = torch.tensor([8, 14, 14, 14], dtype=torch.long)
    tokens[0, 1] = torch.tensor([mask_z, 14, 14, 14], dtype=torch.long)

    pad_mask = make_src_key_padding_mask(tokens, pad_z=pad_z)
    with torch.no_grad():
        logits = forward_logits(model, tokens, src_key_padding_mask=pad_mask, pad_z=pad_z)

    assert torch.is_tensor(logits)
    assert logits.dim() >= 2
