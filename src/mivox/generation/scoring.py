from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from mivox.generation.canonicalize import canonicalize_placed
from mivox.models.ckpt_compat import forward_logits, make_src_key_padding_mask


def build_model_input(
    placed: List[Tuple[int, int, int, int]],
    *,
    probe_pos: Tuple[int, int, int],
    nmax: int,
    pad_z: int,
    mask_z: int,
    coord_mask_value: int,
) -> Tuple[torch.Tensor, int]:
    """
    Build (1,nmax,4) tokens with:
      - placed tokens first (already canonicalized)
      - probe token at index = len(placed)
      - rest PAD
    Returns (tokens, probe_index).
    """
    if len(placed) + 1 > nmax:
        raise ValueError(f"Too many placed tokens: {len(placed)} + probe > nmax={nmax}")

    tokens = torch.full((1, nmax, 4), fill_value=coord_mask_value, dtype=torch.long)
    tokens[:, :, 0] = pad_z

    for i, (Z, x, y, zc) in enumerate(placed):
        tokens[0, i] = torch.tensor([Z, x, y, zc], dtype=torch.long)

    px, py, pz = probe_pos
    probe_idx = len(placed)
    tokens[0, probe_idx] = torch.tensor([mask_z, px, py, pz], dtype=torch.long)
    return tokens, probe_idx


def score_from_logits(
    logits_vec: torch.Tensor,
    *,
    empty_z: int,
    pad_z: int,
    mask_z: int,
    temperature: float = 1.0,
    topk_report: int = 10,
) -> Dict[str, Any]:
    """
    Pure scoring from a single position's logits (V,).

    score = max_{z not in {EMPTY,PAD,MASK}} p(z)
    returns: best_z, best_p, p_empty, topk
    """
    if logits_vec.dim() != 1:
        raise ValueError(f"logits_vec must be 1D (V,), got {tuple(logits_vec.shape)}")

    vec = logits_vec
    if temperature != 1.0:
        vec = vec / float(temperature)

    probs = torch.softmax(vec, dim=-1)

    V = probs.numel()
    special = {empty_z, pad_z, mask_z}
    valid_mask = torch.ones((V,), dtype=torch.bool, device=probs.device)
    for s in special:
        if 0 <= int(s) < V:
            valid_mask[int(s)] = False

    masked = probs.clone()
    masked[~valid_mask] = -1.0
    best_z = int(torch.argmax(masked).item())
    best_p = float(probs[best_z].item())

    p_empty = float(probs[int(empty_z)].item()) if 0 <= int(empty_z) < V else 0.0

    k = int(min(int(topk_report), V))
    topk = torch.topk(probs, k=k)
    top_list = [(int(i), float(p)) for i, p in zip(topk.indices.tolist(), topk.values.tolist())]

    return {
        "best_z": best_z,
        "best_p": best_p,
        "p_empty": p_empty,
        "topk": top_list,
    }


def score_candidate(
    model: torch.nn.Module,
    placed: List[Tuple[int, int, int, int]],
    *,
    pos: Tuple[int, int, int],
    nmax: int,
    pad_z: int,
    mask_z: int,
    empty_z: int,
    coord_mask_value: int,
    temperature: float,
    device: torch.device,
    topk_report: int = 10,
) -> Dict[str, Any]:
    """
    G5-1: 条件付き評価（pos固定、probe=[MASK_Z,pos] を置いて MLM logits を読む）

    score(pos) = max_{z≠empty,pad,mask} p(z | pos, context)
    """
    placed_c = canonicalize_placed(placed)
    tokens, probe_idx = build_model_input(
        placed_c,
        probe_pos=pos,
        nmax=nmax,
        pad_z=pad_z,
        mask_z=mask_z,
        coord_mask_value=coord_mask_value,
    )
    tokens = tokens.to(device)

    pad_mask = make_src_key_padding_mask(tokens, pad_z=pad_z).to(device)

    with torch.no_grad():
        logits = forward_logits(model, tokens, src_key_padding_mask=pad_mask, pad_z=pad_z)  # (B,T,V)

    if logits.dim() != 3:
        raise RuntimeError(f"Expected logits (B,T,V), got {tuple(logits.shape)}")

    vec = logits[0, probe_idx]  # (V,)
    s = score_from_logits(
        vec,
        empty_z=empty_z,
        pad_z=pad_z,
        mask_z=mask_z,
        temperature=temperature,
        topk_report=topk_report,
    )
    return {
        "pos": list(pos),
        "probe_idx": int(probe_idx),
        **s,
    }
