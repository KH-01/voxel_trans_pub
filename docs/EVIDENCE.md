# EVIDENCE.md（工程3：裏付け証拠／再現性パッケージ v_current）
本書は、ADPT（APT-MLM）に関して「申請書面・実装・再現性証拠」を一致させるための裏付け資料である。  
第三者が本リポジトリ（ディレクトリ構成を知らない者）でも、**同一コマンド**で再現できることを主目的とする。

---

## 0. 目的と提出物（このファイルの使い方）
### 0.1 目的
- **manifest.json を“仕様の正本（マスター）”**とし、データ仕様と実装・学習・推論の齟齬を排除する。
- 実験結果（指標）を **「同一コマンドで再現可能」** な形で提示する。
- 発表／提出で説明しやすいように、**ログ・指標・可視化（Plotly）** を工程に含める。

### 0.2 成果物（最低限の提出セット）
- `data/processed/<DATASET>/manifest.json`（仕様の正本）
- `runs/apt_mlm/<EXP>/config.json`（学習設定・データ仕様リンク込み）
- `runs/apt_mlm/<EXP>/best.ckpt`（モデル重み）
- `runs/apt_mlm/<EXP>/metrics.jsonl`（学習ログ）
- `scripts/train/infill_apt_mlm.py` の実行ログ（step-wise 指標を含む）
- 可視化成果物：
  - `artifacts/fig/*.html`（Plotlyインタラクティブ）
  - `artifacts/fig/*.png`（スライド／添付用）

---

## 1. リポジトリの前提
### 1.1 ディレクトリ（主要）
- データ（processed）
  - `data/processed/apt_demo_zoo_file_split/`
    - `train.npy`, `val.npy`, `test.npy`（shape: [n_split, nmax, 4], uint8）
    - `manifest.json`（仕様の正本）
- 実験（runs）
  - `runs/apt_mlm/zoo_file_infill_mt_v1/`
    - `best.ckpt`, `last.ckpt`
    - `config.json`（manifestリンクと data_spec を追記済み）
    - `metrics.jsonl`
- スクリプト（scripts）
  - `build_apt_dataset.py`（データ生成）
  - `pretrain_apt_mlm.py`（学習）
  - `infill_apt_mlm.py`（推論評価：E-6 反復infill）
  - `viz_apt_sample_plotly.py`（CIF→受容野・トークン可視化）
  - `viz_apt_infill_compare_plotly.py`（step推移比較可視化）

### 1.2 仕様の正本（マスター）
- **必ず `manifest.json` を参照**する（READMEや明細書に数値を埋め込んで乖離させない）。
- 本デモ設定の例（`apt_demo_zoo_file_split/manifest.json`）：
  - `N=29`, `nmax=550`
  - `PAD_Z=120`, `MASK_Z=121`, `EMPTY_Z=0`
  - `coord_mask_value = N (=29)`
  - `voxel_size=0.5`, `box_length=14.5`

---

## 2. 環境セットアップ（再現者向け）
### 2.1 推奨（venv）
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### 2.2 GPU（任意）
- `--device cuda` を使用する場合：
  - `torch.cuda.is_available()` が True であること
- AMP（混合精度）：
  - コマンドに `--amp` を付与（推奨）

---

## 3. 工程3（裏付け証拠）— “固定3コマンド”で再現する
ここでは提出・発表で最も強い「固定コマンド3本」を定義する。

1) データ生成（manifest出力）  
2) 学習（E-4相当：Z + coords を扱える前提）  
3) 推論評価（E-6：反復infill + step-wise 指標）

---

## 3-1. データ生成（build → manifest）
### 目的
- CIF群からAPTトークン系列（Z,nx,ny,nz）を生成し、splitと仕様を `manifest.json` に固定する。
- 生成物が `train.npy/val.npy/test.npy + manifest.json` で揃っていることを証拠化する。

### コマンド（固定）
```bash
python scripts/data/build_apt_dataset.py \
  --cif-dir data/raw/demo/cif_zoo \
  --out-dir data/processed/apt_demo_zoo_file_split \
  --num-samples 20000 \
  --split 0.8 0.1 0.1 \
  --box-length 14.5 \
  --voxel-size 0.5 \
  --nmax 550 \
  --empty-ratio 0.5 \
  --center-mode random \
  --rotation discrete \
  --jitter-std 0.0 \
  --seed 0 \
  --workers 8
```

### 成功条件（チェック）
```bash
ls -lh data/processed/apt_demo_zoo_file_split/
# train.npy val.npy test.npy manifest.json があること
```

### 仕様確認（manifestの要点）
```bash
python - <<'PY'
import json
from pathlib import Path
m = json.loads(Path("data/processed/apt_demo_zoo_file_split/manifest.json").read_text(encoding="utf-8"))
spec = m["spec"]
print("N:", spec["N"], "nmax:", spec["nmax"])
print("PAD:", spec["special_tokens"]["PAD"])
print("MASK:", spec["special_tokens"]["MASK"])
print("EMPTY_Z:", spec["special_tokens"]["EMPTY_Z"])
print("box_length:", spec["box_length"], "voxel_size:", spec["voxel_size"])
PY
```

### 提出用ログ抜粋（例）
- `==== build_apt_dataset summary ====` のJSON出力を貼る  
- `filled_samples`, `failed_slots=0` を含める

---

## 3-2. 学習（pretrain → runs/<EXP>/）
### 目的
- `manifest.json` の仕様で学習が行われ、`runs/apt_mlm/<EXP>/` に重み・設定・ログが出力されることを証拠化する。
- **coords masking** 等の難度設定でも破綻しないことを示す（infillタスクとしての裏付け）。

### コマンド（固定：coordsも隠す／real-only）
※exp-nameは提出時に固定する（例：`zoo_file_infill_mt_v1`）
```bash
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --device cuda \
  --preload-device gpu \
  --batch-size 128 \
  --epochs 3 \
  --eval-every 500 \
  --save-every 500 \
  --log-every 50 \
  --amp \
  --seed 0 \
  --mask-mode real \
  --mask-prob 0.15 \
  --mask-coords \
  --coord-mask-strategy one_axis \
  --exp-name zoo_file_infill_mt_v1
```

### 出力（成果物）
- `runs/apt_mlm/zoo_file_infill_mt_v1/`
  - `best.ckpt`
  - `last.ckpt`
  - `config.json`
  - `metrics.jsonl`

### 提出のための必須チェック
#### (1) ファイル存在
```bash
ls -lh runs/apt_mlm/zoo_file_infill_mt_v1/
```

#### (2) config.json が manifest を参照していること
（P0で追記済み：`data_manifest_path` と `data_spec`）
```bash
python - <<'PY'
import json
from pathlib import Path
cfg = json.loads(Path("runs/apt_mlm/zoo_file_infill_mt_v1/config.json").read_text(encoding="utf-8"))
print("data_dir:", cfg.get("data_dir"))
print("data_manifest_path:", cfg.get("data_manifest_path"))
print("data_spec keys:", sorted((cfg.get("data_spec") or {}).keys()))
PY
```

#### (3) 学習ログ（metrics.jsonl）の確認（末尾数行）
```bash
tail -n 5 runs/apt_mlm/zoo_file_infill_mt_v1/metrics.jsonl
```

### 提出用ログ抜粋（推奨）
- ヘッダ：`device`, `N`, `nmax`, `PAD_Z`, `MASK_Z`, `mask_prob`, `mask_mode`, `mask_coords`, `coord_mask_strategy`
- `best_val_loss` もしくは `best` 系の更新ログ
- 最終 eval 行（val_loss / acc 等）

---

## 3-3. 推論評価（E-6：反復infill + step-wise 指標）
### 目的
- 反復infill（iterative refinement）が **実装され、指標が step ごとに出力される**ことを証拠化する。
- `temperature/topk` 等を変えて比較可能であることを示す（提出・発表の説得力）。

### コマンド（固定：温度0＝argmax、topk=0）
```bash
python scripts/train/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda \
  --batch-size 64 --micro-batch-size 64 \
  --split val --num-batches 20 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --steps 10 --temperature 0.0 --topk 0 \
  --seed 0 \
  --amp
```

### 追加比較（任意：温度あり）
```bash
python scripts/train/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda \
  --batch-size 64 --micro-batch-size 64 \
  --split val --num-batches 20 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --steps 10 --temperature 1.0 --topk 0 \
  --seed 0 \
  --amp
```

### 出力（提出で“必須”にする指標）
- `=== E-6 step-wise summary (masked positions) ===` の表（step=1..K）
  - `Z acc`
  - `Coord acc`（x/y/z別を含む）
  - `Strict`（Z+座標一致）
- `=== E-6 final ===`
  - `best_strict` と `at step`

### 提出用ログ抜粋（推奨）
- E-6 実行ヘッダ（N, PAD_Z, MASK_Z, coord_mask_value, steps, temperature, topk）
- step-wise summary（全step）
- final（best_strict）

---

## 4. P0整合（仕様の正本固定）— 提出前の必須検査
### 4.1 目的
- `manifest.json`（データ仕様）  
- `runs/.../config.json`（実験設定）  
- `best.ckpt`（モデルのpad/mask/vocab等）  
の間で、矛盾がないことを示す。

### 4.2 P0チェック（提出前）
（あなたが実行済みの “P0 CONSISTENCY CHECK” を最終ログに添付する）

#### 期待する見え方（例）
- `[manifest master]` に N/nmax/PAD_Z/MASK_Z/coord_mask_value が表示される
- `[ckpt model_spec]` に `pad_z=120`, `mask_z=121`, `z_vocab=122` 等が表示される
- config側に不足キーがあっても `No mismatches`（チェック対象範囲内）ならOK  
  → ただし提出時は、**configに data_manifest_path / data_spec を埋めておく**（P0の運用）

---

## 5. 発表用の可視化（Plotly）— 工程表に組み込む
ここは「ディレクトリを把握していない人」に効く、最重要の提出物である。

### 5-1. CIF→受容野→トークンの可視化（単発）
#### 目的
- CIF由来の原子点群が、受容野ボクセル（N×N×N）へ離散化され、
  (Z,nx,ny,nz) の系列へ変換されることを **図で示す**。

#### コマンド例
```bash
mkdir -p artifacts/fig

python scripts/viz/viz_apt_sample_plotly.py \
  --cif data/raw/demo/cif_zoo/Si_diamond.cif \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --out artifacts/fig/sample_Si_diamond.html
```

#### 提出物
- `artifacts/fig/sample_Si_diamond.html`（インタラクティブ）

---

### 5-2. 反復infillの推移比較（step=1..K）
#### 目的
- stepごとに復元がどう変化するかを **視覚的に示す**。
- `temperature/topk` の違いで、復元の多様性・安定性がどう変わるかを示す。

#### コマンド例（argmax vs temperature=1.0）
```bash
mkdir -p artifacts/fig

python scripts/viz/viz_apt_infill_compare_plotly.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --split val --num-batches 2 --seed 0 \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --steps 10 \
  --out artifacts/fig/infill_compare_argmax_vs_t1.html
```

#### 提出物
- `artifacts/fig/infill_compare_argmax_vs_t1.html`

---

### 5-3. PNG出力（スライド・明細書添付向け）
Plotly HTMLは提出者に便利だが、審査・スライドにはPNGが強い。  
（PNG化は、環境により `kaleido` 等が必要な場合があるため、運用として手順を明記する）

#### 推奨運用
- 基本：HTMLを正本（インタラクティブ証拠）
- 提出：PNGは補助（静的証拠）

#### PNG化（例：plotly.io）
```bash
# もし必要なら（環境により）
pip install -U kaleido
```

---

## 6. 提出パッケージの“最終チェックリスト”
### 6.1 必須ファイル
- [ ] `data/processed/apt_demo_zoo_file_split/manifest.json`
- [ ] `data/processed/apt_demo_zoo_file_split/train.npy`
- [ ] `data/processed/apt_demo_zoo_file_split/val.npy`
- [ ] `data/processed/apt_demo_zoo_file_split/test.npy`
- [ ] `runs/apt_mlm/zoo_file_infill_mt_v1/config.json`（`data_manifest_path` を含む）
- [ ] `runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt`
- [ ] `runs/apt_mlm/zoo_file_infill_mt_v1/metrics.jsonl`
- [ ] `E-6` 実行ログ（step-wise summary + final）
- [ ] `artifacts/fig/*.html`（最低2本：sample, compare）

### 6.2 必須ログ（貼り付ける項目）
- [ ] build_apt_dataset summary（JSON）
- [ ] pretrain 末尾の eval（val_loss/acc 等）
- [ ] infill E-6 step-wise summary（全step）+ final（best_strict）
- [ ] P0 consistency check（manifest/config/ckpt整合）

---

## 7. 工程3の完了条件（この工程が終わったと言える条件）
- (A) 「固定3コマンド」で、第三者が再現できる
- (B) 提出用ログ抜粋がそろっている（上記6.2）
- (C) 可視化HTMLが2本以上生成され、説明可能である
- (D) manifestを正本とする運用が config.json にも反映されている（`data_manifest_path` / `data_spec`）

---

## 8. 次工程（工程4・工程5）への接続
- 工程4：可視化の出力形式固定（HTML/PNGを artifacts に揃える）
- 工程5：README を Quickstart（3コマンド）中心にし、運用の正本を README にする  
  ※数値仕様は manifest 参照を正としてズレを防止する

---

# 付録：最短の“3コマンド（提出用）”
## (1) build
```bash
python scripts/data/build_apt_dataset.py \
  --cif-dir data/raw/demo/cif_zoo \
  --out-dir data/processed/apt_demo_zoo_file_split \
  --num-samples 20000 \
  --split 0.8 0.1 0.1 \
  --box-length 14.5 \
  --voxel-size 0.5 \
  --nmax 550 \
  --empty-ratio 0.5 \
  --center-mode random \
  --rotation discrete \
  --jitter-std 0.0 \
  --seed 0 \
  --workers 8
```

## (2) pretrain
```bash
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --device cuda \
  --preload-device gpu \
  --batch-size 128 \
  --epochs 3 \
  --eval-every 500 \
  --save-every 500 \
  --log-every 50 \
  --amp \
  --seed 0 \
  --mask-mode real \
  --mask-prob 0.15 \
  --mask-coords \
  --coord-mask-strategy one_axis \
  --exp-name zoo_file_infill_mt_v1
```

## (3) infill (E-6)
```bash
python scripts/train/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda \
  --batch-size 64 --micro-batch-size 64 \
  --split val --num-batches 20 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --steps 10 --temperature 0.0 --topk 0 \
  --seed 0 \
  --amp
```
