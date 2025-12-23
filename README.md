# voxel_trans — APT (Atomic Point Tokens) MLM / Infill Pretraining

このリポジトリは、CIF 等の結晶構造から **APT (Atomic Point Tokens)** 形式のデータセットを生成し、Transformer Encoder を用いて **MLM（Masked Language Modeling）** および **欠損補完（Infill）** を学習・評価するための実験基盤です。

APT token は 1 点（スロット）を `[Z, x, y, z]` の 4-tuple で表現します。

- `Z` : 原子番号（0 は Empty、PAD は special token）
- `x,y,z` : 離散格子座標（`0..N`）

---

## 1. 要件

- Python（プロジェクトの `.venv` を推奨）
- PyTorch（CUDA 推奨）
- Plotly（可視化用）

インストール例：

```bash
pip install -r requirements.txt
```

## 2. ディレクトリ構成（重要）
```text
.
├── data/
│   ├── raw/                      # CIF 等の元データ
│   └── processed/
│       └── <dataset_name>/       # build_apt_dataset.py の出力
│           ├── train.npy
│           ├── val.npy
│           ├── test.npy
│           └── manifest.json
├── runs/
│   └── apt_mlm/
│       └── <exp_name>/           # pretrain_apt_mlm.py の出力
│           ├── config.json
│           ├── metrics.jsonl
│           ├── last.ckpt
│           ├── best.ckpt
│           └── (optional) viz/
└── scripts/
    ├── build_apt_dataset.py
    ├── audit_apt_splits.py
    ├── pretrain_apt_mlm.py
    ├── infill_apt_mlm.py
    └── (optional) viz_*.py
```

## 3. データセット生成(sanity 優先:file split 推奨)
### 3.1 データセット
```bash
PYTHONPATH=. python scripts/build_apt_dataset.py \
  --cif-dir data/raw/demo/cif_zoo \
  --out-dir data/processed/apt_demo_zoo_file_split \
  --num-samples 20000 \
  --split 0.8 0.1 0.1 \
  --center-mode random \
  --rotation discrete \
  --seed 0 \
  --workers 8 \
  --split-unit file
```

### 3.2 audit(train/val/test の元素被覆チェック)
```bash
python scripts/audit_apt_splits.py --data-dir data/processed/apt_demo_zoo_file_split
```

val/test に train 未出現の`z`が多い場合、MLM精度が低くなるのは仕様
パイプライン sanity では file split を使い、generalization は別 split 設計で評価します

## 4. 事前学習(pretrain_apt_mlm.py)
### 4.1 基本(Zのみ)
```bash
python scripts/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --device cuda --preload-device gpu \
  --batch-size 128 --epochs 3 \
  --mask-mode real \
  --eval-every 500 --save-every 500 --log-every 50 \
  --amp --seed 0 \
  --exp-name zoo_file_realonly_v1
```

### 4.2 Infill(E-4:Z + coord prediction)
```bash
python scripts/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --device cuda --preload-device gpu \
  --batch-size 128 --epochs 3 \
  --mask-mode real --mask-coords \
  --coord-mask-strategy one_axis \
  --coord-loss-weight 1.0 \
  --mask-prob 0.15 \
  --eval-every 500 --save-every 500 --log-every 50 \
  --amp --seed 0 \
  --exp-name zoo_file_infill_mt_v1
```

### 4.3 resume(中断しても継続できる)
```bash
python scripts/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --device cuda --preload-device gpu \
  --batch-size 128 --epochs 10 \
  --eval-every 500 --save-every 500 --log-every 50 \
  --amp --seed 0 \
  --exp-name zoo_file_infill_mt_v1 \
  --resume runs/apt_mlm/zoo_file_infill_mt_v1/last.ckpt
```

## 5. infill 評価 (`infill_apt_mlm.py`)
### 5.1 E-5 : 1-pass argmax 評価
```bash
python scripts/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda \
  --batch-size 64 --micro-batch-size 32 \
  --split val --num-batches 0 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --seed 0 --amp
```

### 5.2 E-6 : 反復 infill (steps/temperature/topk)
```bash
python scripts/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda \
  --batch-size 64 --micro-batch-size 64 \
  --split val --num-batches 20 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --steps 10 --temperature 0.0 --topk 0 \
  --seed 0 --amp
```

```text
注意
- 現状の実装では`steps`を増やすほど`strict`が悪化する場合がある
- 反復が”改善”になるには、マスク集団固定＋確信度によるアンマスクなどの設計が必要
```

## 6. 可視化
### 6.1 サンプル可視化(データ理解)
```bash
python scripts/viz_apt_sample_plotly.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --split val --index 0 \
  --out runs/apt_mlm/_viz/sample_val_0000.html
```

### 6.2 Infill 比較 (GT/Msked/Pred)
```bash
python scripts/viz_apt_infill_compare_plotly.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --split val --index 0 \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --device cuda --amp \
  --out runs/apt_mlm/zoo_file_infill_mt_v1/viz/compare_val_0000.html
```

## 7. 実験運用ルール(推奨)
- `exp-name`は目的がわかる名前にする
例：`zoo_file_infill_mt_v1`, `zoo_file_realonly_v1`
- 実験結果は必ず`runs/apt_mlm/<exp>/`に閉じ込める
- `metrics.jsonl`は後で学習曲線を作る一次データ（消さない）
- OOM の場合は `--micro-batch-size` を下げる / `--amp` を使う

## 8. 現状の課題(要約)
- Z 予測は高精度だが、座標予測が低精度（coord_acc がボトルネック）

- 反復 infill は step=1 が最良になる傾向がある
→ マスク固定＋確信度アンマスクなど、反復が改善になる設計が次の改善点