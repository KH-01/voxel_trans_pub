# FACTS (P0) — Run Config / Checkpoint “Master”
- date: 2025-12-23 (JST)
- run_dir: runs/apt_mlm/zoo_file_infill_mt_v1/
- config: patent/run_config.snapshot.json
- ckpt: runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt
- hashes:
  - patent/run_config.sha256
  - patent/best_ckpt.sha256

## Governance
- 学習／推論の再現性証拠として、run_dir 配下の config.json と best.ckpt を“正本”として固定する。
- 数値仕様（N, nmax, PAD/MASK など）は manifest.json を正とし、run config はそれに整合させる。

## Next
- P0整合チェック（manifest vs run config vs ckpt model_spec）を実行し、差分があれば修正ポイントとして記録する。
