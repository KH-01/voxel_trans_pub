#!/usr/bin/env python
# scripts/generation/generate_apt.py
from __future__ import annotations

import argparse
import importlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


# -----------------------------
# Utilities
# -----------------------------

def load_class(path: str):
    """
    "mivox.models.apt_mlm:AptTransformerMLM" -> class object
    """
    if ":" not in path:
        raise ValueError(f"--model must be like 'package.module:ClassName', got: {path}")
    mod_name, cls_name = path.split(":", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    return cls


def parse_json_arg(s: str, default: Optional[dict] = None) -> dict:
    if s is None or s == "":
        return {} if default is None else dict(default)
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {s}") from e


def set_global_seed(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def extract_state_dict(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
    """
    Supports checkpoint formats:
      - {"model": state_dict, ...}
      - {"state_dict": state_dict, ...} (PL-style)
      - {"model_state_dict": state_dict, ...}
      - plain state_dict

    Also strips "model." prefix if present.
    """
    sd = ckpt_obj
    if isinstance(ckpt_obj, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in ckpt_obj and isinstance(ckpt_obj[key], dict):
                sd = ckpt_obj[key]
                break

    if not isinstance(sd, dict):
        raise RuntimeError(f"Checkpoint does not contain a dict state_dict. type={type(sd)}")

    # strip common prefix used by wrappers
    if any(k.startswith("model.") for k in sd.keys()):
        sd = {k[len("model."):]: v for k, v in sd.items()}

    # compatibility renames
    rename_map = {
        "lm_head.weight": "mlm_head.weight",
        "lm_head.bias": "mlm_head.bias",
        "input_layer.pos_emb.ex.weight": "input_layer.pos_emb.x_emb.weight",
        "input_layer.pos_emb.ey.weight": "input_layer.pos_emb.y_emb.weight",
        "input_layer.pos_emb.ez.weight": "input_layer.pos_emb.z_emb.weight",
    }

    applied = 0
    for src, dst in rename_map.items():
        if src in sd and dst not in sd:
            sd[dst] = sd[src]
            del sd[src]
            applied += 1
    if applied > 0:
        print(f"[ckpt] applied key renames: {applied}", flush=True)

    return sd


def make_src_key_padding_mask(tokens: torch.Tensor, pad_z: int) -> torch.Tensor:
    return (tokens[..., 0] == int(pad_z))


def forward_logits(model: torch.nn.Module, tokens: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
    out = model(tokens, src_key_padding_mask=src_key_padding_mask)
    print(f"[debug] model out type: {type(out)}", flush=True)

    if torch.is_tensor(out):
        return out

    if isinstance(out, dict):
        for k in ("logits", "lm_logits", "pred", "output"):
            if k in out and torch.is_tensor(out[k]):
                return out[k]
        for v in out.values():
            if torch.is_tensor(v):
                return v
        raise TypeError(f"Model returned dict without Tensor logits. keys={list(out.keys())}")

    if isinstance(out, (tuple, list)):
        for v in out:
            if torch.is_tensor(v):
                return v
        raise TypeError(f"Model returned tuple/list without Tensor logits. types={[type(v) for v in out]}")

    raise TypeError(f"Model returned unsupported type: {type(out)}")


# -----------------------------
# Frontier generation
# -----------------------------

def offsets_l1_upto(hop: int) -> List[Tuple[int, int, int]]:
    hop = int(hop)
    out: List[Tuple[int, int, int]] = []
    for dx in range(-hop, hop + 1):
        for dy in range(-hop, hop + 1):
            for dz in range(-hop, hop + 1):
                l1 = abs(dx) + abs(dy) + abs(dz)
                if 1 <= l1 <= hop:
                    out.append((dx, dy, dz))
    return out


def generate_frontier_6n_radius(
    used_coords: Iterable[Tuple[int, int, int]],
    grid_size: int,
    hop: int,
    forbid: Optional[set] = None,
) -> List[Tuple[int, int, int]]:
    forbid = forbid or set()
    gs = int(grid_size)
    hop = max(1, int(hop))
    offs = offsets_l1_upto(hop)

    frontier: set = set()
    for (x, y, z) in used_coords:
        for (dx, dy, dz) in offs:
            nx, ny, nz = x + dx, y + dy, z + dz
            if not (0 <= nx < gs and 0 <= ny < gs and 0 <= nz < gs):
                continue
            if (nx, ny, nz) in forbid:
                continue
            frontier.add((nx, ny, nz))

    return sorted(frontier)


# -----------------------------
# Constraints
# -----------------------------

def min_voxel_dist_filter(
    candidates: Sequence[Tuple[int, int, int]],
    occupied_atoms: Sequence[Tuple[int, int, int]],
    min_voxel_dist: int,
) -> List[Tuple[int, int, int]]:
    dmin = int(min_voxel_dist)
    if dmin <= 0:
        return list(candidates)
    dmin2 = dmin * dmin

    occ = list(occupied_atoms)
    out: List[Tuple[int, int, int]] = []
    for c in candidates:
        ok = True
        cx, cy, cz = c
        for ox, oy, oz in occ:
            dx, dy, dz = cx - ox, cy - oy, cz - oz
            if (dx * dx + dy * dy + dz * dz) < dmin2:
                ok = False
                break
        if ok:
            out.append(c)
    return out


# -----------------------------
# Candidate scoring / selection
# -----------------------------

@dataclass(frozen=True)
class CandidateEval:
    coord: Tuple[int, int, int]
    best_z: int
    score: float
    p_empty: float


def eval_candidates_batch(
    model: torch.nn.Module,
    base_tokens: torch.Tensor,          # (1,T,4) on CPU is OK
    insert_idx: int,
    candidates: Sequence[Tuple[int, int, int]],
    *,
    device: torch.device,
    pad_z: int,
    mask_z: int,
    empty_z: int,
    banned_z: Sequence[int],
    amp: bool = False,
) -> List[CandidateEval]:
    if len(candidates) == 0:
        return []

    C = len(candidates)

    toks = base_tokens.repeat(C, 1, 1).clone()  # (C,T,4)
    coords = torch.tensor(candidates, dtype=torch.long)
    toks[:, insert_idx, 0] = int(mask_z)
    toks[:, insert_idx, 1:4] = coords

    pad_mask = make_src_key_padding_mask(toks, pad_z=pad_z)

    toks = toks.to(device, non_blocking=True)
    pad_mask = pad_mask.to(device, non_blocking=True)

    with torch.no_grad():
        if amp and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = forward_logits(model, toks, src_key_padding_mask=pad_mask)
        else:
            logits = forward_logits(model, toks, src_key_padding_mask=pad_mask)

    probs = torch.softmax(logits[:, insert_idx, :], dim=-1)

    banned = set(int(z) for z in banned_z)
    banned.add(int(empty_z))

    probs2 = probs.clone()
    for z in banned:
        if 0 <= z < probs2.shape[1]:
            probs2[:, z] = 0.0

    best_p, best_z = torch.max(probs2, dim=-1)
    p_empty = probs[:, int(empty_z)] if 0 <= int(empty_z) < probs.shape[1] else torch.zeros_like(best_p)

    best_p = best_p.detach().cpu().numpy()
    best_z = best_z.detach().cpu().numpy()
    p_empty = p_empty.detach().cpu().numpy()

    out: List[CandidateEval] = []
    for i, coord in enumerate(candidates):
        out.append(CandidateEval(
            coord=tuple(int(v) for v in coord),
            best_z=int(best_z[i]),
            score=float(best_p[i]),
            p_empty=float(p_empty[i]),
        ))
    return out


def select_top_n(cand_evals: Sequence[CandidateEval], n: int) -> List[CandidateEval]:
    n = max(1, int(n))
    ranked = sorted(cand_evals, key=lambda c: (-c.score, c.coord))
    return ranked[: min(n, len(ranked))]


# -----------------------------
# Stop criteria
# -----------------------------

def should_stop_empty_dominant(
    step: int,
    cand_evals: Sequence[CandidateEval],
    *,
    min_steps_before_stop: int,
    empty_stop_threshold: float,
    min_nonempty_prob: float,
    topk: int,
) -> bool:
    if step < int(min_steps_before_stop):
        return False
    if not cand_evals:
        return True

    topk = max(1, int(topk))
    ranked = sorted(cand_evals, key=lambda c: (-c.score, c.coord))
    top = ranked[: min(topk, len(ranked))]

    if all(c.p_empty >= float(empty_stop_threshold) for c in top):
        return True

    if ranked[0].score < float(min_nonempty_prob):
        return True

    return False


# -----------------------------
# Prompt loading
# -----------------------------

def load_prompt_sample(path: Path, sample_index: int) -> np.ndarray:
    """
    Accept:
      - (nmax,4)
      - (1,nmax,4)
      - (N,nmax,4)  -> choose [sample_index]
    """
    arr = np.load(path)
    if arr.ndim == 2:
        if arr.shape[1] != 4:
            raise ValueError(f"Prompt npy must be (*,4). got {arr.shape}")
        return arr.astype(np.int64)

    if arr.ndim == 3:
        if arr.shape[2] != 4:
            raise ValueError(f"Prompt npy must be (N,nmax,4). got {arr.shape}")
        if arr.shape[0] == 1:
            return arr[0].astype(np.int64)
        idx = int(sample_index)
        if not (0 <= idx < arr.shape[0]):
            raise ValueError(f"--sample-index out of range: {idx} for N={arr.shape[0]}")
        return arr[idx].astype(np.int64)

    raise ValueError(f"Prompt npy must be (nmax,4) or (N,nmax,4). got {arr.shape}")


# -----------------------------
# Main
# -----------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()

    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-kwargs-json", default="{}")
    ap.add_argument("--device", default="cpu")

    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--dry-run", action="store_true")

    ap.add_argument("--go-style", action="store_true")
    ap.add_argument("--steps", type=int, default=50)

    ap.add_argument("--sample-npy", default="")
    ap.add_argument("--sample-index", type=int, default=0)
    ap.add_argument("--prompt-k", type=int, default=0)
    ap.add_argument("--prompt-include-empty", action="store_true",
                    help="If set, keep empty(Z=empty_z) tokens in the prompt. Default excludes empties.")

    ap.add_argument("--frontier-limit", type=int, default=64)
    ap.add_argument("--min-voxel-dist", type=int, default=0)
    ap.add_argument("--n-add", type=int, default=1)

    ap.add_argument("--min-steps-before-stop", type=int, default=10)
    ap.add_argument("--empty-stop-threshold", type=float, default=0.99)
    ap.add_argument("--min-nonempty-prob", type=float, default=0.01)
    ap.add_argument("--stop-topk", type=int, default=10)

    ap.add_argument("--log-top-candidates", type=int, default=0)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true")

    ap.add_argument("--pad-z", type=int, default=None)

    ap.add_argument("--init-z", type=int, default=8)
    ap.add_argument("--init-center", action="store_true")
    ap.add_argument("--no-init", action="store_true")

    ap.add_argument("--amp", action="store_true")

    return ap


def main():
    args = build_argparser().parse_args()

    set_global_seed(int(args.seed), bool(args.deterministic))
    device = torch.device(args.device)

    model_kwargs: Dict[str, Any] = parse_json_arg(args.model_kwargs_json, default={})

    pad_z = int(model_kwargs.get("pad_z", 120))
    mask_z = int(model_kwargs.get("mask_z", 121))
    empty_z = int(model_kwargs.get("empty_z", 0))
    coord_mask_value = int(model_kwargs.get("coord_mask_value", model_kwargs.get("coord_mask", 29)))
    nmax = int(model_kwargs.get("nmax", 550))
    grid_size = int(model_kwargs.get("grid_size", 29))

    if args.pad_z is not None:
        pad_z = int(args.pad_z)

    cls = load_class(args.model)
    model = cls(**model_kwargs).to(device).eval()

    ckpt_obj = torch.load(args.ckpt, map_location="cpu")
    state_dict = extract_state_dict(ckpt_obj)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("==== ckpt load report ====", flush=True)
    print(f"ckpt: {args.ckpt}", flush=True)
    print("strict=False", flush=True)
    print(f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if missing:
        print("missing keys (head):", list(missing)[:10], flush=True)
    if unexpected:
        print("unexpected keys (head):", list(unexpected)[:10], flush=True)
    print("===========================", flush=True)

    # init tokens
    tokens = torch.empty((1, nmax, 4), dtype=torch.long)
    tokens[:, :, 0] = pad_z
    tokens[:, :, 1:] = coord_mask_value

    placements: List[dict] = []

    # prompt
    if args.sample_npy:
        arr = load_prompt_sample(Path(args.sample_npy), sample_index=int(args.sample_index))

        zcol = arr[:, 0]
        if args.prompt_include_empty:
            keep = (zcol != pad_z)
        else:
            keep = (zcol != pad_z) & (zcol != empty_z)

        keep_idx = np.where(keep)[0]
        if keep_idx.size == 0:
            used_len = 0
        else:
            k = int(args.prompt_k) if int(args.prompt_k) > 0 else int(keep_idx.size)
            k = min(k, keep_idx.size)
            sel = keep_idx[:k]
            prompt = arr[sel, :]
            tokens[0, :k, :] = torch.from_numpy(prompt).long()
            used_len = k
    else:
        used_len = 0
        if not args.no_init:
            c = (grid_size - 1) // 2
            if args.init_center:
                init_xyz = (c, c, c)
            else:
                # deterministic-ish random center-near (still seed-controlled)
                init_xyz = (c, c, c)  # keep as center by default behavior
            tokens[0, 0, :] = torch.tensor([int(args.init_z), init_xyz[0], init_xyz[1], init_xyz[2]], dtype=torch.long)
            used_len = 1

    def current_used_coords_all(toks: torch.Tensor) -> set:
        t0 = toks[0].detach().cpu().numpy()
        m = (t0[:, 0] != pad_z)
        return set(tuple(map(int, xyz)) for xyz in t0[m, 1:4])

    def current_occupied_atoms(toks: torch.Tensor) -> List[Tuple[int, int, int]]:
        t0 = toks[0].detach().cpu().numpy()
        m = (t0[:, 0] != pad_z) & (t0[:, 0] != empty_z)
        return [tuple(map(int, xyz)) for xyz in t0[m, 1:4]]

    # dry-run forward
    with torch.no_grad():
        pad_mask = make_src_key_padding_mask(tokens, pad_z=pad_z).to(device)
        if bool(pad_mask.all()):
            z_unique = torch.unique(tokens[..., 0]).detach().cpu().tolist()
            raise RuntimeError(
                f"All tokens treated as PAD (pad_z={pad_z}). Unique Z in tokens={z_unique}. "
                f"Fix pad_z/initialization."
            )
        logits = forward_logits(model, tokens.to(device), src_key_padding_mask=pad_mask)

    print("==== dry-run forward ====", flush=True)
    print(f"tokens shape: {tuple(tokens.shape)} dtype={tokens.dtype} device={device}", flush=True)
    print(f"logits shape: {tuple(logits.shape)} dtype={logits.dtype} device={logits.device}", flush=True)

    if logits.dim() == 3:
        b, t, v = logits.shape
        probe_idx = 1 if t > 1 else 0
        probs = torch.softmax(logits[0, probe_idx], dim=-1)
        topk = torch.topk(probs, k=min(10, v))
        print(f"-- top predictions at position {probe_idx} --", flush=True)
        for rank, (idx, p) in enumerate(zip(topk.indices.tolist(), topk.values.tolist()), start=1):
            print(f"{rank:02d}: Z={idx}  p={p:.6f}", flush=True)

    if args.dry_run and not args.go_style:
        return

    if not args.go_style:
        out_npy = f"{args.out_prefix}.npy"
        out_json = f"{args.out_prefix}.json"
        np.save(out_npy, tokens[0].detach().cpu().numpy())
        Path(out_json).write_text(json.dumps({"tokens": tokens[0].detach().cpu().tolist()}, indent=2))
        print(f"[saved] {out_npy} / {out_json}", flush=True)
        return

    # generation loop
    for step in range(int(args.steps)):
        used_coords_all = current_used_coords_all(tokens)
        occupied_atoms = current_occupied_atoms(tokens)

        hop_eff = max(1, int(args.min_voxel_dist)) if int(args.min_voxel_dist) > 0 else 1

        frontier_raw = generate_frontier_6n_radius(
            used_coords=occupied_atoms,
            grid_size=grid_size,
            hop=hop_eff,
            forbid=used_coords_all,
        )

        frontier_after = frontier_raw
        if int(args.min_voxel_dist) > 0:
            frontier_after = min_voxel_dist_filter(frontier_after, occupied_atoms, int(args.min_voxel_dist))

        frontier_limited = frontier_after[: max(0, int(args.frontier_limit))] if int(args.frontier_limit) > 0 else frontier_after

        if len(frontier_limited) == 0:
            print(f"[stop] step={step} frontier empty after constraints", flush=True)
            break

        zcol = tokens[0, :, 0].detach().cpu().numpy()
        pad_positions = np.where(zcol == pad_z)[0]
        if pad_positions.size == 0:
            print(f"[stop] step={step} no PAD slots left (nmax reached)", flush=True)
            break
        insert_idx = int(pad_positions[0])

        banned_z = [empty_z, pad_z, mask_z]
        cand_evals = eval_candidates_batch(
            model=model,
            base_tokens=tokens,
            insert_idx=insert_idx,
            candidates=frontier_limited,
            device=device,
            pad_z=pad_z,
            mask_z=mask_z,
            empty_z=empty_z,
            banned_z=banned_z,
            amp=bool(args.amp),
        )

        print(
            f"[step {step:03d}] frontier raw={len(frontier_raw)} after_constraints={len(frontier_after)} "
            f"after_limit={len(frontier_limited)} hop_eff={hop_eff} n_add={int(args.n_add)}",
            flush=True
        )

        if int(args.log_top_candidates) > 0:
            top_show = select_top_n(cand_evals, int(args.log_top_candidates))
            for i, c in enumerate(top_show):
                x, y, z = c.coord
                print(f"  cand#{i:02d}: coord=({x},{y},{z}) bestZ={c.best_z} score={c.score:.6f} p_empty={c.p_empty:.6f}", flush=True)

        if should_stop_empty_dominant(
            step=step,
            cand_evals=cand_evals,
            min_steps_before_stop=int(args.min_steps_before_stop),
            empty_stop_threshold=float(args.empty_stop_threshold),
            min_nonempty_prob=float(args.min_nonempty_prob),
            topk=int(args.stop_topk),
        ):
            print(f"[stop] step={step} stop criteria met (empty-dominant / low-nonempty)", flush=True)
            break

        chosen = select_top_n(cand_evals, int(args.n_add))

        for j, c in enumerate(chosen):
            x, y, z = c.coord
            Z = int(c.best_z)

            zcol2 = tokens[0, :, 0].detach().cpu().numpy()
            pad_positions2 = np.where(zcol2 == pad_z)[0]
            if pad_positions2.size == 0:
                print(f"[stop] step={step} no PAD slots left (nmax reached)", flush=True)
                break
            insert_idx2 = int(pad_positions2[0])

            tokens[0, insert_idx2, 0] = Z
            tokens[0, insert_idx2, 1] = x
            tokens[0, insert_idx2, 2] = y
            tokens[0, insert_idx2, 3] = z

            placements.append({
                "step": int(step),
                "sub": int(j),
                "Z": int(Z),
                "x": int(x),
                "y": int(y),
                "z": int(z),
                "score": float(c.score),
                "p_empty": float(c.p_empty),
                "insert_idx": int(insert_idx2),
            })

            print(f"[step {step:03d}.{j:02d}] place Z={Z} at ({x},{y},{z}) score={c.score:.6f} p_empty={c.p_empty:.6f}", flush=True)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    out_npy = str(out_prefix) + ".npy"
    out_json = str(out_prefix) + ".json"

    np.save(out_npy, tokens[0].detach().cpu().numpy())

    payload = {
        "tokens": tokens[0].detach().cpu().tolist(),
        "placements": placements,
        "args": vars(args),
        "model_kwargs": model_kwargs,
        "meta": {
            "pad_z": pad_z,
            "mask_z": mask_z,
            "empty_z": empty_z,
            "coord_mask_value": coord_mask_value,
            "nmax": nmax,
            "grid_size": grid_size,
        },
    }
    Path(out_json).write_text(json.dumps(payload, indent=2))
    print(f"[saved] {out_npy} / {out_json}", flush=True)


if __name__ == "__main__":
    main()
