# artifacts/fig/（発表・提出用 可視化アセット）

このディレクトリは、APT/ADPT（Atomic Discrete Positional Transformer）関連の
**可視化成果物（HTML/PNG）を一元管理**するための置き場です。

本プロジェクトでは、サーバ環境（kr1/kr3）で **HTMLを生成**し、
ローカル環境で **PNGへ変換**する「分離フロー」を標準とします。

- サーバ：HTML生成（Chrome不要 / Kaleido不要）
- ローカル：HTML→PNG（Chromeあり想定、または代替手段）

---

## ディレクトリ構成（推奨）

artifacts/fig/
├── html/   # サーバで生成（インタラクティブ）
└── png/    # ローカルで生成（スライド/明細書添付）

---

## 命名規約（推奨）

工程番号＋用途が分かる名前に統一します。

- P4-1（サンプルの可視化）
  - `p4_1_sample_<material>.html`
  - `p4_1_sample_<material>.png`

- P4-2（infill比較の可視化）
  - `p4_2_infill_compare_<setting>.html`
  - `p4_2_infill_compare_<setting>.png`

例：
- `p4_1_sample_si_diamond.html`
- `p4_2_infill_compare_t0_steps10.html`

---

## 生成フロー（標準運用）

### (A) サーバ側：HTMLのみ生成（Chrome導入不可のため）

#### P4-1: CIF→受容野内点群/トークン可視化（HTML）
```bash
mkdir -p artifacts/fig/html

python scripts/viz/viz_apt_sample_plotly.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --cif data/raw/demo/cif_zoo/Si_diamond.cif \
  --seed 0 \
  --out-html artifacts/fig/html/p4_1_sample_si_diamond.html
