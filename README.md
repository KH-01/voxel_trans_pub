# voxel_trans — APT (Atomic Point Tokens) MLM / Infill Pretraining

このリポジトリは、CIF 等の結晶構造から **APT (Atomic Point Tokens)** 形式のデータセットを生成し、  
Transformer Encoder を用いて **MLM（Masked Language Modeling）** および **欠損補完（Infill）** を学習・評価するための実験基盤です。

APT token は 1 点（スロット）を `[Z, x, y, z]` の 4-tuple で表現します。

- `Z` : 原子番号（0 は Empty、PAD/MASK は special token）
- `x,y,z` : 離散格子座標（`0..N-1` が実座標、`N` は PAD/MASK/coord-mask に使う予約値）

---

## 0. このREADMEの設計方針（重要）

### 0.1 仕様の“正本”は manifest.json
数値（`N, nmax, PAD_Z, MASK_Z, voxel_size, box_length ...`）は README に固定値で埋めず、  
**各データセットディレクトリの `manifest.json` を正本**として参照します。

- 例：`data/processed/<dataset>/manifest.json`

この方針により、申請書面／実装／再現性証拠の齟齬（ズレ）を防ぎます。

### 0.2 “再現性証拠”は runs と artifacts
- 学習ログ・メトリクス：`runs/apt_mlm/<exp>/metrics.jsonl`
- チェックポイント：`runs/apt_mlm/<exp>/best.ckpt`, `last.ckpt`
- 可視化成果物：`artifacts/fig/html/*.html`（インタラクティブ）

---

## 1. ディレクトリ構成（要点）

```
.
├── data/
│   ├── raw/                # CIF 生データ
│   └── processed/          # APT データ（train/val/test.npy + manifest.json）
├── runs/apt_mlm/           # 学習結果（ckpt, metrics, config）
├── scripts/                # 再現コマンドの入口（build / pretrain / infill / viz）
├── src/mivox/              # 実装（dataset / tokenizer / model）
├── artifacts/              # 発表用の生成物（図のHTMLなど）
└── tests/                  # 最低限の形式テスト
```

---

## 2. Quickstart（最短3コマンドで再現）

以下は「データ生成 → 学習 → infill評価」までを 3 ステップで再現する最短経路です。  
（実際の数値は **manifest.json が正本**です）

### 2.1 APTデータ生成（manifest.json 出力付き）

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

成功すると以下が出力されます：

- `data/processed/apt_demo_zoo_file_split/train.npy`
- `data/processed/apt_demo_zoo_file_split/val.npy`
- `data/processed/apt_demo_zoo_file_split/test.npy`
- `data/processed/apt_demo_zoo_file_split/manifest.json`

### 2.2 事前学習（APT MLM / Infill向け）

例（coordsも隠す＝infill寄り）：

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
  --mask-coords \
  --exp-name zoo_file_infill_v1
```

成果物：
- `runs/apt_mlm/zoo_file_infill_v1/{best.ckpt,last.ckpt,metrics.jsonl,config.json}`

### 2.3 infill評価（E-6：反復infill + step-wise 指標）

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

出力：
- stepごとの `Z acc / Coord acc(x,y,z) / Strict` を表示
- best step を表示（例：`best_strict ... at step=1`）

---

## 3. データ仕様（APT token / special token）

### 3.1 token 形式
- 1スロット = `[Z, x, y, z]`（dtype は通常 `uint8`）
- 長さは固定：`nmax`（例：550）

### 3.2 special token の扱い（正本は manifest.json）
`manifest.json` の `spec.special_tokens` を参照してください。

例（デモ設定の一例）：
- PAD：`[PAD_Z, N, N, N]`
- MASK：`[MASK_Z, N, N, N]`
- coord_mask_value：原則 `N` を使用（coords を隠す時の予約値）

---

## 4. 実験ログ（E-2 / E-3 / E-4 / E-6）運用

このリポジトリでは「実験名 = runsのディレクトリ名」で運用します。

- 学習：`runs/apt_mlm/<exp>/metrics.jsonl`  
- 推論：標準出力ログ（必要に応じて `logs/` へリダイレクト）

推奨ルール：
- `--exp-name` は目的が分かる命名にする（例：`zoo_file_infill_mt_v1`）
- 再現に必要なものは `config.json` に集約する（P0で整合を取る）

---

## 5. “修正ポイント執行”モードの工程（P4後回し）

ここからは「実験を増やす」より、申請書面・実装・再現性証拠を一致させることを主目的に切り替えます。  
工程は、(1)矛盾解消 → (2)裏付け証拠作成 → (3)発表／提出物の整備 → (4)必要なら実装拡張、の順が最短です。

### P0：基準固定（仕様の“正本”を確定）
- [P0-1] `manifest.json(spec)` を“正本”として、申請書面の数値を一致させる  
- [P0-2] `runs/apt_mlm/<exp>/config.json` と manifest の整合を確認し、必要なら追記して固定

### P1：請求項の修正（差分の解消）
- [P1-1] 生成ステップを「反復infill（iterative refinement）」として条文化  
- [P1-2] 停止条件（Empty等）を現状整合版に落とす  
- [P1-3] 格子決定／付加属性／バイアスは、現状整合がないなら削除 or 別態様へ移す

成果物（推奨）：
- `patent/claims_v_current.md`

### P2：明細書の修正（実施例の整合）
- [P2-1] 実施例の固定値（nmax, PAD/MASK 等）を manifest 正本へ一致  
- [P2-2] “BERT等列挙”を、実装中心（Transformer Encoder + MLM/infill）へ修正  
- [P2-3] coords masking / multi-task / iterative refinement を効果と構成として追記

成果物（推奨）：
- `patent/spec_v_current.md`

### P3：裏付け証拠（再現性パッケージ）
- [P3-1] データ生成（manifest出力）コマンド＋出力例
- [P3-2] 学習（E-4相当）再現コマンドを1本に固定
- [P3-3] 推論評価（E-6）再現コマンドを1本に固定
- [P3-4] `metrics.jsonl` の読み方（best / step-wise）を定義

成果物（推奨）：
- `EVIDENCE.md`

### P4：発表用可視化（Plotly）— 後回し（現状の実行環境では不可）
現状、サーバ側で以下の制約があるため **P4は後回し**とします。

- `plotly.express` が pandas を要求（→ pandas導入が必要）
- `fig.write_image()` が Kaleido/Chrome を要求（→ Chrome導入不可の環境がある）

方針：
- サーバでは **HTML生成のみ**を実行可能な形に寄せる
- PNG化は **ローカル環境で別工程**として分離する

※ `artifacts/fig/README.md` に、HTML→PNG の分離運用をまとめます（運用の正本）。

### P5：README整備（運用方法の“正本”）
- [P5-1] README を Quickstart（3コマンド）中心に
- [P5-2] 数値の正本は manifest 参照（READMEへの埋め込みを最小化）
- [P5-3] P4 を後回し工程として明記（環境依存を切り分ける）

---

## 6. 可視化（P4）について：いま使える最小運用

### 6.1 サーバ側（HTMLのみ）
例：APTサンプルのHTMLを出す（PNGは出さない）

```bash
python scripts/viz/viz_apt_sample_plotly.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --split val --index 0 \
  --out artifacts/fig/html/p4_1_sample_val0.html
```

補足：
- `viz_apt_sample_plotly.py` の引数仕様に従って実行してください（`--cif` を受けない版の場合があります）
- CIF指定で可視化したい場合は、スクリプト側の仕様（引数）に合わせて拡張してください

### 6.2 ローカル側（PNG化）
PNG化は環境依存が大きいので、ローカルPCで行う運用に切り出します。  
詳細は `artifacts/fig/README.md` を参照してください。

---

## 7. よくあるトラブル（再現性のために明記）

### 7.1 manifest.json が見当たらない
- `data/processed/<dataset>/manifest.json` を探してください
- `scripts/data/build_apt_dataset.py` は出力ディレクトリ直下に `manifest.json` を生成します

### 7.2 Plotlyで pandas が無いと言われる
- `plotly.express` を使う実装だと pandas が必要です
- サーバ環境で入れられない場合は、`plotly.graph_objects` へ寄せるか、HTMLのみ運用にします（P4後回し）

### 7.3 PlotlyのPNG出力で Chrome が必要と言われる
- Kaleido v1+ は Chrome を要求します
- Chrome導入不可の環境では、PNGはローカル分離（P4後回し）にします

---

## 8. 参考：主要スクリプト

- `scripts/data/build_apt_dataset.py`：CIF→APT dataset（manifest生成）
- `scripts/train/pretrain_apt_mlm.py`：MLM/infill向け事前学習
- `scripts/train/infill_apt_mlm.py`：E-6 反復infill評価（steps/temperature/topk + step-wise指標）
- `scripts/viz/viz_apt_sample_plotly.py`：APTサンプル可視化（HTML）
- `scripts/viz/viz_apt_infill_compare_plotly.py`：infillのステップ比較可視化（HTML）

---

## 9. ライセンス / 注意
- CIF等の入力データの取り扱いは、各データのライセンスに従ってください。
- 申請書面（請求項／明細書）の運用は、本READMEとは別に `patent/` 配下で版管理することを推奨します。
