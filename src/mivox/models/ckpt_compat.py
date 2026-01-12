"""
Checkpoint compatibility utilities for APT generation.

Goal (G1):
- Absorb state_dict key mismatches across training/serving code versions.
- Provide a unified forward -> logits interface for generation experiments.

Design:
- First pass: exact match via (prefix stripping + conservative rewrite rules)
- Second pass: heuristic fill for remaining missing keys using:
    - exact shape match
    - light name-hint scoring (head/mlm/classifier, pos/x/y/z emb, etc.)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
from torch import nn


# -----------------------------
# Checkpoint loading
# -----------------------------

def load_raw_checkpoint(ckpt_path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    """Load a torch checkpoint (.ckpt/.pt/.pth)."""
    ckpt_path = str(ckpt_path)
    return torch.load(ckpt_path, map_location=map_location)


def extract_state_dict(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
    """
    Extract a state_dict from common checkpoint formats.

    Supports:
      - PyTorch Lightning: {"state_dict": {...}, ...}
      - Plain torch: {...} where values are tensors
      - {"model": {...}} or {"model_state_dict": {...}} (common conventions)
    """
    if isinstance(ckpt_obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in ckpt_obj and isinstance(ckpt_obj[key], dict):
                maybe_sd = ckpt_obj[key]
                if all(isinstance(v, torch.Tensor) for v in maybe_sd.values()):
                    return dict(maybe_sd)
        # If dict itself looks like a state_dict
        if ckpt_obj and all(isinstance(v, torch.Tensor) for v in ckpt_obj.values()):
            return dict(ckpt_obj)

    raise ValueError(
        "Could not extract a state_dict from checkpoint object. "
        "Expected a dict with 'state_dict' or a plain state_dict."
    )


# -----------------------------
# Key normalization / remapping
# -----------------------------

_KNOWN_PREFIXES: Tuple[str, ...] = (
    "model.",
    "net.",
    "module.",          # DataParallel / DDP wrappers
    "_orig_mod.",       # torch.compile wrapper
)

# Conservative rewrite rules: we ONLY apply them as candidates, and only accept if:
# (1) candidate key exists in model_state_dict AND (2) tensor shape matches.
_REWRITE_RULES: Tuple[Tuple[str, str], ...] = (
    # ---- input layer / embedding naming ----
    (r"^input_layer\.", "apt_input."),
    (r"^apt_input\.", "input_layer."),

    # ---- encoder naming variants ----
    (r"^transformer_encoder\.", "encoder."),
    (r"^encoder\.", "transformer_encoder."),
    (r"^transformer\.", "encoder."),
    (r"^encoder\.", "transformer."),

    # ---- head naming variants ----
    (r"^mlm_head\.", "z_head."),
    (r"^z_head\.", "mlm_head."),
    (r"^head\.", "mlm_head."),
    (r"^mlm_head\.", "head."),
    (r"^classifier\.", "mlm_head."),
    (r"^mlm_head\.", "classifier."),
    (r"^lm_head\.", "mlm_head."),
    (r"^mlm_head\.", "lm_head."),

    # ---- x/y/z embedding naming variants (common) ----
    (r"\bx_embedding\b", "x_emb"),
    (r"\by_embedding\b", "y_emb"),
    (r"\bz_embedding\b", "z_emb"),
    (r"\bx_emb\b", "x_embedding"),
    (r"\by_emb\b", "y_embedding"),
    (r"\bz_emb\b", "z_embedding"),

    # ---- IMPORTANT: ckpt uses ex/ey/ez for axis embeddings ----
    # input_layer.pos_emb.ex.weight -> input_layer.pos_emb.x_emb.weight (and y/z)
    (r"\bpos_emb\.ex\.", "pos_emb.x_emb."),
    (r"\bpos_emb\.ey\.", "pos_emb.y_emb."),
    (r"\bpos_emb\.ez\.", "pos_emb.z_emb."),
    # reverse (just in case)
    (r"\bpos_emb\.x_emb\.", "pos_emb.ex."),
    (r"\bpos_emb\.y_emb\.", "pos_emb.ey."),
    (r"\bpos_emb\.z_emb\.", "pos_emb.ez."),

    # ---- generic abbreviations ----
    (r"\bpos_embedding\b", "pos_emb"),
    (r"\bpos_emb\b", "pos_embedding"),
    (r"\bpositional_embedding\b", "pos_emb"),
    (r"\bz_embedding\b", "z_emb"),
    (r"\bz_emb\b", "z_embedding"),
    (r"\btoken_emb\b", "z_emb"),
    (r"\bz_emb\b", "token_emb"),
)


def _strip_known_prefixes(key: str) -> List[str]:
    out = [key]
    for p in _KNOWN_PREFIXES:
        if key.startswith(p):
            out.append(key[len(p):])
    return out


def _apply_rewrite_rules(key: str) -> List[str]:
    cands = [key]
    for pat, rep in _REWRITE_RULES:
        if re.search(pat, key):
            cands.append(re.sub(pat, rep, key))
    return cands


def _generate_key_candidates(key: str) -> List[str]:
    """
    Generate candidate keys for a given checkpoint key.
    Order is important: earlier candidates have priority.
    """
    cands: List[str] = []
    for k1 in _strip_known_prefixes(key):
        for k2 in _apply_rewrite_rules(k1):
            if k2 not in cands:
                cands.append(k2)
    return cands


@dataclass
class CkptLoadReport:
    matched: int
    dropped: int
    missing: int
    unexpected: int
    shape_mismatch: int
    missing_keys: List[str]
    unexpected_keys: List[str]
    shape_mismatch_keys: List[str]
    dropped_keys: List[str]
    heuristic_mapped: List[str]


def _tokenize_name(s: str) -> List[str]:
    parts = []
    for p in s.replace(".", "_").split("_"):
        if p:
            parts.append(p.lower())
    return parts


def _score_name_hint(model_k: str, ckpt_k: str) -> int:
    mk = model_k.lower()
    ck = ckpt_k.lower()

    score = 0

    # exact suffix match gives strong hint
    if ck.endswith(model_k.split(".", 1)[-1].lower()):
        score += 8

    # weight/bias alignment
    if mk.endswith(".weight") and ck.endswith(".weight"):
        score += 3
    if mk.endswith(".bias") and ck.endswith(".bias"):
        score += 3

    # head / mlm / classifier
    head_words = ("mlm", "head", "classifier", "proj", "out", "lm_head")
    if any(w in mk for w in ("mlm_head", "head", "classifier")):
        score += 2
        if any(w in ck for w in head_words):
            score += 6

    # positional embeddings
    if "pos_emb" in mk or "pos" in mk:
        if "pos" in ck:
            score += 4
        if "emb" in ck:
            score += 2

    # axis-specific x/y/z embedding preference
    for axis in ("x_emb", "y_emb", "z_emb", "x_embedding", "y_embedding", "z_embedding", "ex", "ey", "ez"):
        if axis in mk:
            if axis in ck:
                score += 10
            else:
                ax = axis[0]
                if (f".{ax}_" in ck) or (f"_{ax}_" in ck) or (f".{ax}." in ck) or (f"_{ax}." in ck):
                    score += 3
                if "emb" in ck:
                    score += 2

    # token overlap bonus
    mtoks = set(_tokenize_name(model_k))
    ctoks = set(_tokenize_name(ckpt_k))
    score += min(6, len(mtoks & ctoks))

    return score


def _heuristic_fill_missing(
    model_sd: Mapping[str, torch.Tensor],
    ckpt_sd: Mapping[str, torch.Tensor],
    new_sd: Dict[str, torch.Tensor],
    used_ckpt_keys: set[str],
) -> List[str]:
    heuristic_logs: List[str] = []

    missing = [k for k in model_sd.keys() if k not in new_sd]
    if not missing:
        return heuristic_logs

    shape_index: Dict[Tuple[int, ...], List[str]] = {}
    for ckpt_k, ckpt_v in ckpt_sd.items():
        if ckpt_k in used_ckpt_keys:
            continue
        if not torch.is_tensor(ckpt_v):
            continue
        shape = tuple(ckpt_v.shape)
        shape_index.setdefault(shape, []).append(ckpt_k)

    THRESH = 9  # conservative

    for mk in missing:
        mshape = tuple(model_sd[mk].shape)
        candidates = shape_index.get(mshape, [])
        if not candidates:
            continue

        scored = [(ck, _score_name_hint(mk, ck)) for ck in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)

        best_ck, best_sc = scored[0]
        if len(scored) >= 2 and scored[1][1] == best_sc:
            continue
        if best_sc < THRESH:
            continue

        new_sd[mk] = ckpt_sd[best_ck]
        used_ckpt_keys.add(best_ck)
        heuristic_logs.append(f"{best_ck} -> {mk} (shape={mshape}, score={best_sc})")
        shape_index[mshape] = [k for k in shape_index[mshape] if k != best_ck]

    return heuristic_logs


def remap_state_dict_to_model(
    ckpt_state_dict: Mapping[str, torch.Tensor],
    model_state_dict: Mapping[str, torch.Tensor],
    *,
    drop_unmatched: bool = True,
) -> Tuple[Dict[str, torch.Tensor], CkptLoadReport]:
    model_keys = set(model_state_dict.keys())

    new_sd: Dict[str, torch.Tensor] = {}
    used_model_keys: set[str] = set()
    used_ckpt_keys: set[str] = set()

    dropped_keys: List[str] = []
    shape_mismatch_keys: List[str] = []
    unexpected_keys: List[str] = []

    for ckpt_k, ckpt_v in ckpt_state_dict.items():
        found = False
        for cand in _generate_key_candidates(ckpt_k):
            if cand in model_keys:
                if tuple(model_state_dict[cand].shape) == tuple(ckpt_v.shape):
                    if cand not in used_model_keys:
                        new_sd[cand] = ckpt_v
                        used_model_keys.add(cand)
                        used_ckpt_keys.add(ckpt_k)
                    found = True
                    break
                else:
                    shape_mismatch_keys.append(
                        f"{ckpt_k} -> {cand} (ckpt{tuple(ckpt_v.shape)} != model{tuple(model_state_dict[cand].shape)})"
                    )
        if not found:
            if drop_unmatched:
                dropped_keys.append(ckpt_k)
            else:
                new_sd[ckpt_k] = ckpt_v
                unexpected_keys.append(ckpt_k)

    heuristic_logs = _heuristic_fill_missing(model_state_dict, ckpt_state_dict, new_sd, used_ckpt_keys)

    missing_keys = sorted(list(model_keys - set(new_sd.keys())))
    report = CkptLoadReport(
        matched=len(new_sd),
        dropped=len(dropped_keys),
        missing=len(missing_keys),
        unexpected=len(unexpected_keys),
        shape_mismatch=len(shape_mismatch_keys),
        missing_keys=missing_keys[:200],
        unexpected_keys=unexpected_keys[:200],
        shape_mismatch_keys=shape_mismatch_keys[:200],
        dropped_keys=dropped_keys[:200],
        heuristic_mapped=heuristic_logs[:200],
    )
    return new_sd, report


def load_state_dict_compat(
    model: nn.Module,
    ckpt_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = False,
    drop_unmatched: bool = True,
    verbose: bool = True,
) -> CkptLoadReport:
    ckpt_obj = load_raw_checkpoint(ckpt_path, map_location=map_location)
    ckpt_sd = extract_state_dict(ckpt_obj)

    model_sd = model.state_dict()
    remapped_sd, report = remap_state_dict_to_model(ckpt_sd, model_sd, drop_unmatched=drop_unmatched)

    incompatible = model.load_state_dict(remapped_sd, strict=strict)

    try:
        actual_missing = list(incompatible.missing_keys)
        actual_unexpected = list(incompatible.unexpected_keys)
        report.missing = len(actual_missing)
        report.unexpected = len(actual_unexpected)
        report.missing_keys = actual_missing[:200]
        report.unexpected_keys = actual_unexpected[:200]
    except Exception:
        pass

    if verbose:
        _print_report(ckpt_path, report, strict=strict, drop_unmatched=drop_unmatched)

    return report


def _print_report(ckpt_path: str | Path, report: CkptLoadReport, *, strict: bool, drop_unmatched: bool) -> None:
    ckpt_path = str(ckpt_path)
    print("==== ckpt_compat report ====")
    print(f"ckpt: {ckpt_path}")
    print(f"strict={strict} drop_unmatched={drop_unmatched}")
    print(
        f"matched={report.matched} dropped={report.dropped} "
        f"missing={report.missing} unexpected={report.unexpected} shape_mismatch={report.shape_mismatch}"
    )
    if report.heuristic_mapped:
        print("-- heuristic mapped (first 20) --")
        for s in report.heuristic_mapped[:20]:
            print(" ", s)
    if report.shape_mismatch_keys:
        print("-- shape mismatch (first 20) --")
        for s in report.shape_mismatch_keys[:20]:
            print(" ", s)
    if report.missing_keys:
        print("-- missing (first 20) --")
        for s in report.missing_keys[:20]:
            print(" ", s)
    if report.unexpected_keys:
        print("-- unexpected (first 20) --")
        for s in report.unexpected_keys[:20]:
            print(" ", s)
    if report.dropped_keys:
        print("-- dropped ckpt keys (first 20) --")
        for s in report.dropped_keys[:20]:
            print(" ", s)
    print("============================")


# -----------------------------
# Forward API normalization
# -----------------------------

def make_src_key_padding_mask(tokens: torch.Tensor, *, pad_z: int = 120) -> torch.Tensor:
    if tokens.dim() == 2:
        z = tokens[:, 0]
        return (z == pad_z).unsqueeze(0)
    if tokens.dim() == 3:
        z = tokens[:, :, 0]
        return z == pad_z
    raise ValueError(f"tokens must be (T,4) or (B,T,4), got {tuple(tokens.shape)}")


def forward_logits(
    model: nn.Module,
    tokens: torch.Tensor,
    *,
    src_key_padding_mask: Optional[torch.Tensor] = None,
    pad_z: int = 120,
    **kwargs: Any,
) -> torch.Tensor:
    if src_key_padding_mask is None:
        try:
            src_key_padding_mask = make_src_key_padding_mask(tokens, pad_z=pad_z)
        except Exception:
            src_key_padding_mask = None

    if hasattr(model, "forward_logits") and callable(getattr(model, "forward_logits")):
        out = model.forward_logits(tokens, src_key_padding_mask=src_key_padding_mask, **kwargs)
        return _extract_logits(out)

    token_forward_error = None
    try:
        out = model(tokens, src_key_padding_mask=src_key_padding_mask, **kwargs)
        return _extract_logits(out)
    except TypeError:
        pass
    except Exception as e:
        token_forward_error = e

    try:
        out = model(tokens, **kwargs)
        return _extract_logits(out)
    except Exception as e:
        token_only_error = e

    if tokens.dim() == 2 and tokens.size(-1) == 4:
        z, nx, ny, nz = tokens[:, 0], tokens[:, 1], tokens[:, 2], tokens[:, 3]
    elif tokens.dim() == 3 and tokens.size(-1) == 4:
        z, nx, ny, nz = tokens[:, :, 0], tokens[:, :, 1], tokens[:, :, 2], tokens[:, :, 3]
    else:
        raise RuntimeError(
            "forward_logits: could not call model with tokens, and tokens are not shaped (...,4). "
            f"token_forward_error={token_forward_error} token_only_error={token_only_error}"
        )

    try:
        out = model(z, nx, ny, nz, src_key_padding_mask=src_key_padding_mask, **kwargs)
        return _extract_logits(out)
    except Exception as e:
        raise RuntimeError(
            "forward_logits: all forward call patterns failed.\n"
            f"- tokens+mask error: {token_forward_error}\n"
            f"- tokens-only error: {token_only_error}\n"
            f"- legacy(z,nx,ny,nz) error: {e}\n"
        ) from e


def _extract_logits(out: Any) -> torch.Tensor:
    if torch.is_tensor(out):
        return out

    if isinstance(out, dict):
        for k in ("logits", "z_logits", "pred_logits", "out"):
            v = out.get(k, None)
            if torch.is_tensor(v):
                return v
        for v in out.values():
            if torch.is_tensor(v):
                return v

    if isinstance(out, (tuple, list)):
        for v in out:
            if torch.is_tensor(v):
                return v

    raise TypeError(f"Could not extract logits from model output of type {type(out)}")


# -----------------------------
# Small helpers (CLI convenience)
# -----------------------------

def parse_json_arg(s: str | None, default: Optional[dict] = None) -> dict:
    if s is None:
        return {} if default is None else dict(default)
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {s}") from e
