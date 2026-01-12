#!/usr/bin/env bash
# scripts/run_generation_sweep.sh
set -euo pipefail

CKPT="${CKPT:-runs/apt_mlm/zoo_mlm_v1/best.ckpt}"
DEVICE="${DEVICE:-cuda}"
OUTDIR="${OUTDIR:-artifacts/gen/sweep}"

MODEL="${MODEL:-mivox.models.apt_mlm:AptTransformerMLM}"

# IMPORTANT:
# - Keep this JSON as a *valid JSON string* (keys must be in double quotes).
# - Wrap the whole default in single quotes to prevent bash from stripping quotes.
MODEL_KWARGS_JSON_DEFAULT='{"grid_size":29,"nmax":550,"pad_z":120,"mask_z":121,"empty_z":0,"coord_mask_value":29,"d_model":256,"nhead":8,"num_layers":6,"dim_feedforward":1024,"dropout":0.1,"norm_first":false}'
MODEL_KWARGS_JSON="${MODEL_KWARGS_JSON:-$MODEL_KWARGS_JSON_DEFAULT}"

mkdir -p "${OUTDIR}"

for seed in $(seq 0 9); do
  out_prefix="${OUTDIR}/seed${seed}/go_gen"
  mkdir -p "$(dirname "${out_prefix}")"

  python scripts/generation/generate_apt_seeded.py \
    --seed "${seed}" \
    --deterministic \
    --ckpt "${CKPT}" \
    --model "${MODEL}" \
    --model-kwargs-json "${MODEL_KWARGS_JSON}" \
    --device "${DEVICE}" \
    --go-style \
    --steps 50 \
    --min-steps-before-stop 10 \
    --empty-stop-threshold 0.99 \
    --min-nonempty-prob 0.01 \
    --stop-topk 10 \
    --frontier-limit 256 \
    --log-top-candidates 10 \
    --out-prefix "${out_prefix}"
done

echo "[done] sweep saved under: ${OUTDIR}"
