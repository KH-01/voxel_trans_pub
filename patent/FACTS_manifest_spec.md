# FACTS (P0) — Dataset Spec “Master”
- date: 2025-12-23 (JST)
- master: data/processed/apt_demo_zoo_file_split/manifest.json
- snapshot: patent/manifest_spec.snapshot.json

## Master Spec (from manifest.json)
- box_length: 14.5
- voxel_size: 0.5
- N (grid size): 29
- nmax (sequence length): 550
- empty_ratio: 0.5
- center_mode: random
- rotation: discrete
- jitter_std: 0.0
- token_dtype: uint8

## Special Tokens (from manifest.json)
- EMPTY_Z: 0
- PAD token:  Z=120, coords=(29,29,29)
- MASK token: Z=121, coords=(29,29,29)
- coord_mask_value (coords masking): N=29  ※座標のマスク値は N を使用

## Notes / Governance
- 本プロジェクトの数値仕様の“正本”は manifest.json とする。
- README / 明細書 / 請求項で数値を記載する場合は、manifest.json に一致させる。
