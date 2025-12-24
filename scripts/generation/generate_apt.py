#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
APT "Go-style" generation script.

Goal:
- Load an existing APT MLM checkpoint from this repo (various ckpt formats supported)
- Start from one or more seed tokens (Z,nx,ny,nz)
- Iteratively place multiple [MASK] probes, predict (Z,nx,ny,nz) for each probe,
  select top candidates, and "commit" n_add atoms per step.

This script is designed to be robust against:
- ckpt wrappers (Lightning: {"state_dict": ...}, etc.)
- key prefixes ("model.", "module.", etc.)
- head naming differences (head_nx vs head_x, etc.)

Data spec (master) is read from:
  --data-dir <dir>/manifest.json

Special tokens (from manifest):
- EMPTY_Z = 0   (Empty site)
- PAD_Z   = 120 (PAD token)
- MASK_Z  = 121 (MASK token)
- coord_mask_value = N (e.g., 29) for PAD/MASK coords

Output:
- --out-npy  : uint8 array [nmax,4]
- --out-json : metadata + committed atoms list
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- allow "from src.mivox..." without PYTHONPATH in most cases ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# -----------------------------
# Data spec helpers
# -----------------------------
@dataclass
class DataSpec:
    N: int
    nmax: int
    pad_z: int
    mask_z: int
    empty_z: int
    coord_mask_value: int
    box_length: float
    voxel_size: float

    @staticmethod
    def from_manifest(manifest: Dict[str, Any]) -> "DataSpec":
        spec = manifest["spec"]
        N = int(spec["N"])
        nmax = int(spec["nmax"])
        pad_z = int(spec["special_tokens"]["PAD"][0])
        mask_z = int(spec["special_tokens"]["MASK"][0])
        empty_z = int(spec["special_tokens"]["EMPTY_Z"])
        coord_mask_value = int(N)  # rule: coords PAD/MASK value = N
        box_length = float(spec["box_length"])
        voxel_size = float(spec["voxel_size"])
        return DataSpec(
            N=N,
            nmax=nmax,
            pad_z=pad_z,
            mask_z=mask_z,
            empty_z=empty_z,
            coord_mask_value=coord_mask_value,
            box_length=box_length,
            voxel_size=voxel_size,
        )


# -----------------------------
# Checkpoint helpers
# -----------------------------
def extract_state_dict(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
    """
    Accepts various checkpoint formats and returns a raw state_dict.
    Supports:
      - raw state_dict (key->Tensor)
      - dict with "state_dict"
      - other common keys
    """
    if isinstance(ckpt_obj, dict):
        for k in ("state_dict", "model_state_dict", "model", "net", "weights"):
            if k in ckpt_obj and isinstance(ckpt_obj[k], dict):
                cand = ckpt_obj[k]
                if any(torch.is_tensor(v) for v in cand.values()):
                    return cand
        if any(torch.is_tensor(v) for v in ckpt_obj.values()):
            return ckpt_obj
    raise RuntimeError(
        f"Unsupported checkpoint format: type={type(ckpt_obj)} "
        f"keys={list(ckpt_obj.keys())[:30] if isinstance(ckpt_obj, dict) else 'N/A'}"
    )


def strip_prefix_by_suffix(sd: Dict[str, torch.Tensor], need_suffixes: Tuple[str, ...]) -> Dict[str, torch.Tensor]:
    """
    Find a key that endswith one of need_suffixes, treat the preceding part as prefix,
    and strip it from all keys. If no match, return as-is.
    """
    for sfx in need_suffixes:
        if sfx in sd:
            return sd

    for k in list(sd.keys()):
        for sfx in need_suffixes:
            if k.endswith(sfx):
                prefix = k[: -len(sfx)]
                out: Dict[str, torch.Tensor] = {}
                for kk, v in sd.items():
                    if kk.startswith(prefix):
                        out[kk[len(prefix):]] = v
                    else:
                        out[kk] = v
                for sfx2 in need_suffixes:
                    if sfx2 in out:
                        return out
    return sd


def maybe_strip_known_prefixes(sd: Dict[str, torch.Tensor], prefixes: Tuple[str, ...] = ("module.", "model.")) -> Dict[str, torch.Tensor]:
    """
    If keys are consistently prefixed with known prefixes, strip them.
    """
    for p in prefixes:
        if any(k.startswith(p) for k in sd.keys()):
            stripped = { (k[len(p):] if k.startswith(p) else k): v for k, v in sd.items() }
            # only adopt if it increases compatibility (heuristic)
            if len(stripped) == len(sd):
                sd = stripped
    return sd


def pick_first_match(keys: List[str], preferred_contains: List[str]) -> Optional[str]:
    """
    Return the first key that contains any preferred token (case-insensitive),
    otherwise return the first key if exists.
    """
    if not keys:
        return None
    low = [(k, k.lower()) for k in keys]
    for tok in preferred_contains:
        t = tok.lower()
        for k, kl in low:
            if t in kl:
                return k
    return keys[0]


def infer_model_hparams_from_ckpt(ckpt: Dict[str, Any], sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """
    Best-effort extraction. Falls back to shape inference.
    """
    hp: Dict[str, Any] = {}

    # 1) explicit specs from checkpoint (if present)
    for k in ("model_spec", "hparams", "hyper_parameters", "config", "cfg"):
        if isinstance(ckpt, dict) and k in ckpt and isinstance(ckpt[k], dict):
            d = ckpt[k]
            for kk in ("d_model", "nhead", "num_layers", "dim_feedforward", "dropout", "norm_first", "z_vocab"):
                if kk in d:
                    hp[kk] = d[kk]

    # 2) infer from embeddings
    z_emb_key_candidates = (
        "input_layer.z_emb.weight",
        "input_layer.z_embedding.weight",
    )
    zkey = None
    for k in z_emb_key_candidates:
        if k in sd:
            zkey = k
            break
    if zkey is None:
        # try suffix search
        for kk in sd.keys():
            for sfx in z_emb_key_candidates:
                if kk.endswith(sfx):
                    zkey = kk
                    break
            if zkey:
                break

    if zkey is not None:
        w = sd[zkey]
        hp.setdefault("z_vocab", int(w.shape[0]))
        hp.setdefault("d_model", int(w.shape[1]))

    # 3) infer num_layers by scanning encoder layers
    if "num_layers" not in hp:
        layers = set()
        for k in sd.keys():
            if k.startswith("encoder.layers."):
                # encoder.layers.{i}.*
                parts = k.split(".")
                if len(parts) > 2 and parts[2].isdigit():
                    layers.add(int(parts[2]))
        if layers:
            hp["num_layers"] = int(max(layers) + 1)

    # Defaults if still missing
    hp.setdefault("nhead", 8)
    hp.setdefault("dim_feedforward", 1024)
    hp.setdefault("dropout", 0.1)
    hp.setdefault("norm_first", False)

    return hp


# -----------------------------
# Model (compatible naming)
# -----------------------------
class PosEmb3D(nn.Module):
    """
    Coordinate embeddings with axis modules named ex/ey/ez
    to match common ckpt keys:
      input_layer.pos_emb.ex.weight, .ey.weight, .ez.weight
    """
    def __init__(self, N: int, d_model: int):
        super().__init__()
        self.N = int(N)
        self.pad_idx = int(N)  # coords use N as mask/pad value
        vocab = int(N) + 1
        self.ex = nn.Embedding(vocab, d_model, padding_idx=self.pad_idx)
        self.ey = nn.Embedding(vocab, d_model, padding_idx=self.pad_idx)
        self.ez = nn.Embedding(vocab, d_model, padding_idx=self.pad_idx)

    def forward(self, nx: torch.Tensor, ny: torch.Tensor, nz: torch.Tensor) -> torch.Tensor:
        return self.ex(nx) + self.ey(ny) + self.ez(nz)


class APTInputLayer(nn.Module):
    """
    input_layer.* naming compatible with ckpt.
    """
    def __init__(self, z_vocab: int, pad_z: int, N: int, d_model: int):
        super().__init__()
        self.z_emb = nn.Embedding(int(z_vocab), int(d_model), padding_idx=int(pad_z))
        self.pos_emb = PosEmb3D(N=int(N), d_model=int(d_model))
        self.norm = nn.LayerNorm(int(d_model))

    def forward(self, z: torch.Tensor, nx: torch.Tensor, ny: torch.Tensor, nz: torch.Tensor) -> torch.Tensor:
        x = self.z_emb(z) + self.pos_emb(nx, ny, nz)
        return self.norm(x)


class APTMLM(nn.Module):
    """
    Minimal APT MLM model:
      input_layer -> TransformerEncoder (encoder.* keys) -> heads

    Heads are created dynamically with names that match the checkpoint,
    but forward always returns canonical keys: z, nx, ny, nz.
    """
    def __init__(
        self,
        *,
        N: int,
        z_vocab: int,
        pad_z: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        norm_first: bool,
        head_names: Dict[str, str],  # canonical -> actual attribute name
        coord_vocab: int,
    ):
        super().__init__()
        self.N = int(N)
        self.z_vocab = int(z_vocab)
        self.coord_vocab = int(coord_vocab)  # usually N (29), sometimes N+1

        self.input_layer = APTInputLayer(z_vocab=self.z_vocab, pad_z=int(pad_z), N=self.N, d_model=int(d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=bool(norm_first),
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=int(num_layers))

        # dynamic heads (create modules with ckpt-matching names)
        self._head_names = dict(head_names)

        # z head
        setattr(self, self._head_names["z"], nn.Linear(int(d_model), int(self.z_vocab)))
        # coord heads
        setattr(self, self._head_names["nx"], nn.Linear(int(d_model), int(self.coord_vocab)))
        setattr(self, self._head_names["ny"], nn.Linear(int(d_model), int(self.coord_vocab)))
        setattr(self, self._head_names["nz"], nn.Linear(int(d_model), int(self.coord_vocab)))

    def forward(
        self,
        z: torch.Tensor,
        nx: torch.Tensor,
        ny: torch.Tensor,
        nz: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x = self.input_layer(z, nx, ny, nz)
        h = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        head_z = getattr(self, self._head_names["z"])
        head_nx = getattr(self, self._head_names["nx"])
        head_ny = getattr(self, self._head_names["ny"])
        head_nz = getattr(self, self._head_names["nz"])
        return {
            "z": head_z(h),
            "nx": head_nx(h),
            "ny": head_ny(h),
            "nz": head_nz(h),
        }


def choose_head_names(sd: Dict[str, torch.Tensor], z_vocab: int, N: int) -> Tuple[Dict[str, str], int]:
    """
    Inspect state_dict keys and select head module names that exist in the checkpoint.
    Returns:
      head_names: canonical->actual
      coord_vocab: int (from head weight out_features; fallback to N)
    """
    # candidates: only "head-like" weights not under encoder/input_layer
    head_w_keys = []
    for k in sd.keys():
        if not k.endswith(".weight"):
            continue
        if k.startswith("encoder.") or k.startswith("input_layer."):
            continue
        if "head" in k.lower():
            head_w_keys.append(k)

    # map: name -> out_features
    name_to_out = {}
    for k in head_w_keys:
        w = sd[k]
        if w.ndim == 2:
            name = k[:-len(".weight")]
            name_to_out[name] = int(w.shape[0])

    # find z-head names by out_features == z_vocab
    z_heads = [n for n, out in name_to_out.items() if out == int(z_vocab)]
    # coord head candidates by out_features == N or N+1
    coord_heads_N = [n for n, out in name_to_out.items() if out == int(N)]
    coord_heads_Np1 = [n for n, out in name_to_out.items() if out == int(N) + 1]

    coord_vocab = int(N)
    coord_heads = coord_heads_N
    if len(coord_heads) < 3 and len(coord_heads_Np1) >= 3:
        coord_heads = coord_heads_Np1
        coord_vocab = int(N) + 1

    # choose z head
    z_name = pick_first_match(z_heads, preferred_contains=["head_z", "z_head", "atom", "Z", "species", "type"])
    if z_name is None:
        # fallback to common name (may not load)
        z_name = "head_z"

    # choose coord heads (nx, ny, nz)
    nx_name = pick_first_match(coord_heads, preferred_contains=["head_nx", "nx", "head_x", ".x", "coordx", "posx"])
    ny_name = pick_first_match(coord_heads, preferred_contains=["head_ny", "ny", "head_y", ".y", "coordy", "posy"])
    nz_name = pick_first_match(coord_heads, preferred_contains=["head_nz", "nz", "head_zc", "head_zcoord", ".z", "coordz", "posz"])

    # if duplicates or missing, fill deterministically from remaining
    chosen = set([n for n in (nx_name, ny_name, nz_name) if n is not None])
    remaining = [n for n in coord_heads if n not in chosen]

    def fill(name: Optional[str]) -> str:
        nonlocal remaining
        if name is not None:
            return name
        if remaining:
            v = remaining[0]
            remaining = remaining[1:]
            return v
        return "head_nx"  # last resort

    nx_name = fill(nx_name)
    ny_name = fill(ny_name)
    nz_name = fill(nz_name)

    # ensure they are distinct if possible
    if len({nx_name, ny_name, nz_name}) < 3 and len(coord_heads) >= 3:
        # force distinct
        uniq = []
        for n in coord_heads:
            if n not in uniq:
                uniq.append(n)
        nx_name, ny_name, nz_name = uniq[:3]

    head_names = {"z": z_name, "nx": nx_name, "ny": ny_name, "nz": nz_name}
    return head_names, coord_vocab


def build_model_from_ckpt(ckpt_path: Path, ds: DataSpec, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    ckpt_obj = torch.load(str(ckpt_path), map_location="cpu")
    sd_raw = extract_state_dict(ckpt_obj)

    # normalize prefixes by looking for known required suffixes
    need_suffixes = (
        "input_layer.z_emb.weight",
        "input_layer.z_embedding.weight",
    )
    sd = strip_prefix_by_suffix(sd_raw, need_suffixes)
    sd = maybe_strip_known_prefixes(sd, prefixes=("module.", "model.", "net."))

    # locate z embedding key
    zkey = None
    for k in need_suffixes:
        if k in sd:
            zkey = k
            break
    if zkey is None:
        # try suffix match
        for kk in sd.keys():
            if kk.endswith(need_suffixes[0]) or kk.endswith(need_suffixes[1]):
                zkey = kk
                break
    if zkey is None:
        preview = [k for k in sd.keys() if ("input_layer" in k.lower() or "z_emb" in k.lower() or "z_embedding" in k.lower())][:120]
        raise RuntimeError(
            "state_dict does not contain expected z-embedding keys.\n"
            f"searched={need_suffixes}\n"
            f"matched_preview_keys(<=120)={preview}\n"
        )

    z_w = sd[zkey]
    z_vocab = int(z_w.shape[0])
    d_model = int(z_w.shape[1])

    # infer/obtain hparams
    ckpt_dict = ckpt_obj if isinstance(ckpt_obj, dict) else {}
    hp = infer_model_hparams_from_ckpt(ckpt_dict, sd)
    nhead = int(hp.get("nhead", 8))
    num_layers = int(hp.get("num_layers", 6))
    dim_feedforward = int(hp.get("dim_feedforward", 1024))
    dropout = float(hp.get("dropout", 0.1))
    norm_first = bool(hp.get("norm_first", False))

    # detect head names from sd
    head_names, coord_vocab = choose_head_names(sd, z_vocab=z_vocab, N=ds.N)

    model = APTMLM(
        N=ds.N,
        z_vocab=z_vocab,
        pad_z=ds.pad_z,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        norm_first=norm_first,
        head_names=head_names,
        coord_vocab=coord_vocab,
    )

    # load weights
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.to(device)
    model.eval()

    model_spec = {
        "d_model": d_model,
        "nhead": nhead,
        "num_layers": num_layers,
        "dim_feedforward": dim_feedforward,
        "dropout": dropout,
        "norm_first": norm_first,
        "z_vocab": z_vocab,
        "coord_vocab": coord_vocab,
        "pad_z": ds.pad_z,
        "mask_z": ds.mask_z,
        "empty_z": ds.empty_z,
        "head_names": head_names,
        "load_state_dict": {
            "strict": False,
            "missing_keys": missing[:],
            "unexpected_keys": unexpected[:],
        },
    }

    # concise print
    def _prev(xs: List[str], n: int = 12) -> List[str]:
        return xs[:n]

    print(f"[model_spec] d_model={d_model} nhead={nhead} num_layers={num_layers} ff={dim_feedforward} "
          f"dropout={dropout} norm_first={norm_first} z_vocab={z_vocab} coord_vocab={coord_vocab}")
    print("[heads] ", head_names)
    print("[load_state_dict] strict=False")
    print(f"  missing_keys({len(missing)}) preview: {_prev(missing)}")
    print(f"  unexpected_keys({len(unexpected)}) preview: {_prev(unexpected)}")

    return model, model_spec


# -----------------------------
# Sampling helpers
# -----------------------------
def topk_filter_logits(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    v, _ = torch.topk(logits, k, dim=-1)
    thresh = v[..., -1].unsqueeze(-1)
    return torch.where(logits < thresh, torch.full_like(logits, -1e9), logits)


def sample_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
    topk: int,
    forbidden: Optional[torch.Tensor] = None,
) -> Tuple[int, float]:
    """
    Return (sampled_index, prob_of_sampled_index).
    forbidden: bool mask [V] where True -> disallow
    """
    x = logits.clone()
    if forbidden is not None:
        x = x.masked_fill(forbidden, -1e9)
    x = x / max(1e-8, float(temperature))
    x = topk_filter_logits(x, int(topk))
    probs = F.softmax(x, dim=-1)
    idx = int(torch.multinomial(probs, 1).item())
    p = float(probs[idx].item())
    return idx, p


def voxel_dist_ok(pos: Tuple[int, int, int], occupied: List[Tuple[int, int, int]], min_voxel_dist: int) -> bool:
    """
    Simple Euclidean voxel distance constraint.
    min_voxel_dist=0 => always ok
    """
    if min_voxel_dist <= 0:
        return True
    md2 = float(min_voxel_dist) ** 2
    x, y, z = pos
    for (a, b, c) in occupied:
        dx = x - a
        dy = y - b
        dz = z - c
        if (dx * dx + dy * dy + dz * dz) < md2:
            return False
    return True


# -----------------------------
# Go-style generation
# -----------------------------
@torch.no_grad()
def generate_go_style(
    model: nn.Module,
    ds: DataSpec,
    *,
    seed_atoms: List[Tuple[int, int, int, int]],
    steps: int,
    num_probes: int,
    n_add: int,
    temperature: float,
    topk_z: int,
    topk_coord: int,
    threshold: float,
    min_voxel_dist: int,
    device: torch.device,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Returns:
      tokens_uint8: [nmax,4]
      meta: dict
    """
    # initialize with PAD
    z = torch.full((1, ds.nmax), ds.pad_z, dtype=torch.long, device=device)
    nx = torch.full((1, ds.nmax), ds.coord_mask_value, dtype=torch.long, device=device)
    ny = torch.full((1, ds.nmax), ds.coord_mask_value, dtype=torch.long, device=device)
    nz = torch.full((1, ds.nmax), ds.coord_mask_value, dtype=torch.long, device=device)

    committed: List[Tuple[int, int, int, int]] = []
    occupied: List[Tuple[int, int, int]] = []

    # place seeds
    for i, (Z, x, y, zz) in enumerate(seed_atoms):
        if i >= ds.nmax:
            break
        z[0, i] = int(Z)
        nx[0, i] = int(x)
        ny[0, i] = int(y)
        nz[0, i] = int(zz)
        committed.append((int(Z), int(x), int(y), int(zz)))
        occupied.append((int(x), int(y), int(zz)))

    print("[seed_atoms]")
    for a in committed:
        print(f"  {a}")

    def forward_logits(z_t, nx_t, ny_t, nz_t, pad_mask):
        # APTMLM forward supports src_key_padding_mask
        try:
            out = model(z_t, nx_t, ny_t, nz_t, src_key_padding_mask=pad_mask)
        except TypeError:
            # fallback without mask
            out = model(z_t, nx_t, ny_t, nz_t)
        # normalize outputs
        if isinstance(out, dict):
            # accept nx/ny/nz or x/y/z
            def g(k1, k2):
                return out[k1] if k1 in out else out[k2]
            logits_z = out["z"]
            logits_nx = g("nx", "x")
            logits_ny = g("ny", "y")
            logits_nz = g("nz", "zcoord") if "nz" not in out and "z" in out and out["z"].shape[-1] != ds.N else out.get("nz", out.get("z", None))
            if logits_nz is None or logits_nz is logits_z:
                logits_nz = g("nz", "z")
            return {"z": logits_z, "nx": logits_nx, "ny": logits_ny, "nz": logits_nz}
        if isinstance(out, (tuple, list)) and len(out) == 4:
            return {"z": out[0], "nx": out[1], "ny": out[2], "nz": out[3]}
        raise RuntimeError(f"Unexpected model output type: {type(out)}")

    # forbidden masks
    # Z vocab size is model-dependent; infer from logits at runtime each step
    stats_steps: List[Dict[str, Any]] = []

    for step in range(int(steps)):
        # current committed length
        k0 = len(committed)
        if k0 >= ds.nmax:
            print(f"[stop] reached nmax={ds.nmax}")
            break

        # place probes (MASK tokens)
        z_in = z.clone()
        nx_in = nx.clone()
        ny_in = ny.clone()
        nz_in = nz.clone()

        probes = []
        for j in range(int(num_probes)):
            idx = k0 + j
            if idx >= ds.nmax:
                break
            z_in[0, idx] = ds.mask_z
            nx_in[0, idx] = ds.coord_mask_value
            ny_in[0, idx] = ds.coord_mask_value
            nz_in[0, idx] = ds.coord_mask_value
            probes.append(idx)

        pad_mask = (z_in == ds.pad_z)  # [1,nmax] bool

        pack = forward_logits(z_in, nx_in, ny_in, nz_in, pad_mask)

        logits_z = pack["z"][0]   # [nmax, z_vocab]
        logits_x = pack["nx"][0]  # [nmax, coord_vocab]
        logits_y = pack["ny"][0]
        logits_zz = pack["nz"][0]

        z_vocab = int(logits_z.shape[-1])
        coord_vocab = int(logits_x.shape[-1])

        # forbid PAD/MASK tokens for Z sampling
        forbidden_z = torch.zeros((z_vocab,), dtype=torch.bool, device=device)
        if 0 <= ds.pad_z < z_vocab:
            forbidden_z[ds.pad_z] = True
        if 0 <= ds.mask_z < z_vocab:
            forbidden_z[ds.mask_z] = True

        # coord vocab: usually N or N+1. If N+1, forbid coord_mask_value=N for sampling coords
        forbidden_coord = None
        if coord_vocab == ds.N + 1:
            forbidden_coord = torch.zeros((coord_vocab,), dtype=torch.bool, device=device)
            forbidden_coord[ds.coord_mask_value] = True  # forbid N

        candidates = []
        for idx in probes:
            # sample Z
            z_idx, pz = sample_from_logits(
                logits_z[idx],
                temperature=float(temperature),
                topk=int(topk_z),
                forbidden=forbidden_z,
            )

            # Empty or special => treat as "no atom"
            if z_idx == ds.empty_z:
                continue
            if z_idx == ds.pad_z or z_idx == ds.mask_z:
                continue
            if z_idx < 0 or z_idx >= z_vocab:
                continue

            if pz < float(threshold):
                continue

            # sample coords
            x_idx, px = sample_from_logits(
                logits_x[idx],
                temperature=float(temperature),
                topk=int(topk_coord),
                forbidden=forbidden_coord,
            )
            y_idx, py = sample_from_logits(
                logits_y[idx],
                temperature=float(temperature),
                topk=int(topk_coord),
                forbidden=forbidden_coord,
            )
            zc_idx, pzc = sample_from_logits(
                logits_zz[idx],
                temperature=float(temperature),
                topk=int(topk_coord),
                forbidden=forbidden_coord,
            )

            # if coord vocab == N, indices are 0..N-1; ok
            # if coord vocab == N+1, forbidden prevents choosing N
            if not (0 <= x_idx < ds.N and 0 <= y_idx < ds.N and 0 <= zc_idx < ds.N):
                continue

            pos = (int(x_idx), int(y_idx), int(zc_idx))

            # avoid duplicates
            if pos in occupied:
                continue
            # optional min voxel distance
            if not voxel_dist_ok(pos, occupied, int(min_voxel_dist)):
                continue

            conf = float(pz)  # primary confidence by Z probability
            candidates.append({"Z": int(z_idx), "pos": pos, "conf": conf})

        if not candidates:
            print(f"[stop] step={step} no candidates (all Empty or below threshold)")
            stats_steps.append({"step": step, "candidates": 0, "added": 0})
            break

        candidates.sort(key=lambda x: x["conf"], reverse=True)

        added = 0
        for c in candidates:
            if added >= int(n_add):
                break
            pos = c["pos"]
            if pos in occupied:
                continue
            if not voxel_dist_ok(pos, occupied, int(min_voxel_dist)):
                continue
            committed.append((c["Z"], pos[0], pos[1], pos[2]))
            occupied.append(pos)
            added += 1

        # write back to tensors (commit at tail)
        # Keep committed in the front contiguous slots.
        for i, (Z, x, y, zz) in enumerate(committed[: ds.nmax]):
            z[0, i] = int(Z)
            nx[0, i] = int(x)
            ny[0, i] = int(y)
            nz[0, i] = int(zz)

        stats_steps.append({"step": step, "candidates": int(len(candidates)), "added": int(added)})
        print(f"[step {step}] candidates={len(candidates)} added={added} total={len(committed)}")

        if added == 0:
            print(f"[stop] step={step} added=0")
            break

    # build output tokens
    out = np.zeros((ds.nmax, 4), dtype=np.uint8)
    out[:, 0] = np.uint8(ds.pad_z)
    out[:, 1:] = np.uint8(ds.coord_mask_value)

    keep = min(len(committed), ds.nmax)
    for i in range(keep):
        Z, x, y, zz = committed[i]
        out[i, 0] = np.uint8(Z)
        out[i, 1] = np.uint8(x)
        out[i, 2] = np.uint8(y)
        out[i, 3] = np.uint8(zz)

    meta = {
        "data_spec": {
            "N": ds.N,
            "nmax": ds.nmax,
            "PAD_Z": ds.pad_z,
            "MASK_Z": ds.mask_z,
            "EMPTY_Z": ds.empty_z,
            "coord_mask_value": ds.coord_mask_value,
            "voxel_size": ds.voxel_size,
            "box_length": ds.box_length,
        },
        "generation": {
            "steps": int(steps),
            "num_probes": int(num_probes),
            "n_add": int(n_add),
            "temperature": float(temperature),
            "topk_z": int(topk_z),
            "topk_coord": int(topk_coord),
            "threshold": float(threshold),
            "min_voxel_dist": int(min_voxel_dist),
        },
        "result": {
            "num_committed": int(len(committed)),
            "committed_atoms": [{"Z": int(Z), "nx": int(x), "ny": int(y), "nz": int(zz)} for (Z, x, y, zz) in committed],
            "step_stats": stats_steps,
        },
    }
    return out, meta


# -----------------------------
# CLI
# -----------------------------
def parse_seed_tokens(s: str) -> List[Tuple[int, int, int, int]]:
    """
    Accept:
      "8,14,14,14"
      "8,14,14,14;12,10,10,10"
    """
    s = s.strip()
    if not s:
        return []
    atoms = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        vals = [int(x.strip()) for x in part.split(",")]
        if len(vals) != 4:
            raise ValueError(f"--seed-token must be 'Z,nx,ny,nz' or multiple separated by ';' (got: {part})")
        atoms.append((vals[0], vals[1], vals[2], vals[3]))
    return atoms


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--seed-token", type=str, required=True, help='e.g. "8,14,14,14" or "8,14,14,14;26,10,10,10"')

    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--num-probes", type=int, default=32)
    p.add_argument("--n-add", type=int, default=4)

    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--topk-z", type=int, default=20)
    p.add_argument("--topk-coord", type=int, default=20)
    p.add_argument("--threshold", type=float, default=0.35)

    p.add_argument("--min-voxel-dist", type=int, default=0)

    p.add_argument("--out-npy", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)

    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--seed", type=int, default=0)

    args = p.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    ckpt_path = Path(args.ckpt)
    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found: {manifest_path}")

    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    ds = DataSpec.from_manifest(man)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    print("=== APT GO-GENERATION ===")
    print(f"device={device}")
    print(f"[data_spec] N={ds.N} nmax={ds.nmax} PAD_Z={ds.pad_z} MASK_Z={ds.mask_z} EMPTY_Z={ds.empty_z} coord_mask_value={ds.coord_mask_value}")

    model, model_spec = build_model_from_ckpt(ckpt_path, ds=ds, device=device)

    seed_atoms = parse_seed_tokens(args.seed_token)

    tokens, meta = generate_go_style(
        model=model,
        ds=ds,
        seed_atoms=seed_atoms,
        steps=int(args.steps),
        num_probes=int(args.num_probes),
        n_add=int(args.n_add),
        temperature=float(args.temperature),
        topk_z=int(args.topk_z),
        topk_coord=int(args.topk_coord),
        threshold=float(args.threshold),
        min_voxel_dist=int(args.min_voxel_dist),
        device=device,
    )

    # add model_spec + file paths
    meta["model_spec"] = model_spec
    meta["paths"] = {
        "ckpt": str(ckpt_path),
        "data_dir": str(data_dir),
        "manifest": str(manifest_path),
        "out_npy": str(Path(args.out_npy)),
        "out_json": str(Path(args.out_json)),
    }

    out_npy = Path(args.out_npy)
    out_json = Path(args.out_json)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    np.save(str(out_npy), tokens)
    out_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[saved] {out_npy}")
    print(f"[saved] {out_json}")


if __name__ == "__main__":
    main()
