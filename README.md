# mivox

本リポジトリは、材料情報学（CIF/ASE）を入力として機械学習用データを生成するためのパイプラインを提供します。

- 既存: **Voxelデータセット生成**（3D voxel / density grid）
- 追加: **APT（Atomic Positional Transformer, 囲碁方式）トークン列データセット生成**（離散座標の原子トークン列）

---

## 既存: Voxel データセット（従来）

既存の voxelizer / pipeline / `scripts/build_voxel_dataset.py` により、
CIF等からボクセル表現（例: `vox32_box10_sig0p5_z+q`）を生成します。

本READMEでは、既存Voxel機構の詳細は省略します（既存のREADME記述・ノートブックを参照）。

---

## 新規: APT（Atomic Positional Transformer）トークン列

### 概要

APTは、局所化学環境を「囲碁方式」の離散占有として扱い、BERT形式で学習するための入力表現です。

- 1トークン = **(Z, nx, ny, nz)** の4-tuple
- dtype（保存）: `uint8`（0..255）
- 立方体サイズ: `L = 14.5 Å`
- 格子幅: `Box = 0.5 Å`
- `N = int(round(L / Box))`（ハードコード禁止）  
  → 既定値では `N=29`、座標インデックスは `0..28`

### 特殊トークン

- Empty atom: `Z=0`（「原子なし」トークン。座標は通常の 0..N-1）
- `[PAD] = (Z=120, nx=ny=nz=N)`（固定長用パディング）
- `[MASK] = (Z=121, nx=ny=nz=N)`（学習時マスク）

### 1サンプル仕様

- 固定長: `NMAX = 550`
- shape: `[NMAX, 4]`
- `Natom <= NMAX`（余りは `[PAD]` で埋める）

---

## APTデータ生成（CLI）

### コマンド例

```bash
python scripts/build_apt_dataset.py \
  --cif-dir data/raw/c2db/cif \
  --out-dir data/processed/apt_seq29_box14p5_res0p5_z+xyz \
  --num-samples 100000 \
  --split 0.8 0.1 0.1 \
  --box-length 14.5 \
  --voxel-size 0.5 \
  --nmax 550 \
  --empty-ratio 0.5 \
  --center-mode oxygen \
  --rotation discrete \
  --jitter-std 0.0 \
  --seed 0
```

## note
### APT配列とは何か
- 1トークン=`(Z, nx, ny, nz)`の4要素
    - `z`:原子番号
    - `nx,ny,nz`:立方体内の離散格子インデックス(0...N-1)
- dtyp:`uint8`
- 1サンプル(=1つの中しん原紙周りの局所環境)
    - shape = `[NMAX, 4]`
    - 実トークン数が少ない場合は`[PAD]`で埋める

ex)
```charp
[
  [16, 14, 14, 14],   # S at center-like voxel
  [30, 15, 14, 14],   # Zn neighbor
  [ 0, 13, 14, 14],   # Empty token
  ...
  [120, 29, 29, 29],  # PAD
  [120, 29, 29, 29],  # PAD
]
```
ここで`N=29`なので、`PAD`の座標が`(29,29,29)`

### APT配列 -> 256次元表現への変換
入力
- `tokens_u8`:`[B, NMAX, 4] uint8`

取り出し
- `z = tokens[...,0].long()`
- `nx, ny, nz = tokens[...,1:].long()`

Embedding
- `z_emb = Embedding(z_vocab, d_model)(Z)`
- `x_emb = Embedding(N+1, d_model)(nx)`
- `y_emb = Embedding(N+1, d_model)(ny)`
- `zpos_emb = Embedding(N+1, d_model)(nz)`
- `pos_emb = x_emb + y_emb + zpos_emb`
- `out = z_emb + pos_emb`
-> `out`が[B, NMAX, 256]

### 「APT配列が256次元」ではない理由
APT配列は 保存形式が uint8で、意味としては

- “原子種ID（Z）”

- “格子セルID（nx,ny,nz）”

という **カテゴリ（離散値）**です。
これをそのまま float にしても Transformer は扱えないので、カテゴリを Embeddingで実数ベクトルに写像します。

つまり、

- APT配列はトークンID列

- 256次元はトークン埋め込み後の特徴量

という関係です。

### 具体例：あなたの train.npy は何を持っているか

train.npy は

- shape: [16000, 550, 4]

- dtype: uint8

で、意味は

- 16000サンプル
- 各サンプルは 550個のトークン
- 各トークンは (Z,nx,ny,nz) の4要素

です。

そして学習時に

- [B,550,4] uint8
↓ CrystalInputLayer（Embedding）
- [B,550,256] float32
↓ Transformer Encoder
- [B,550,256] float32（文脈表現）
↓ Head
- 予測（例：Zの分類logits [B,550,z_vocab]）

になります。

```py
### bash(terminal)に入力
python - <<'PY'
import json, numpy as np, torch
base="data/processed/apt_demo_zns_box14p5_res0p5_nmax550"
m=json.load(open(f"{base}/manifest.json","r",encoding="utf-8"))
N=int(m["spec"]["N"])

x=np.load(f"{base}/train.npy", mmap_mode="r")
tokens=torch.from_numpy(x[:4])  # [4,550,4] uint8
print("APT tokens:", tokens.shape, tokens.dtype)

Z=tokens[...,0].long()
nx=tokens[...,1].long()
print("Z range:", int(Z.min()), int(Z.max()))
print("nx range:", int(nx.min()), int(nx.max()))

# Dummy embedding: z(0..121), pos(0..N)
d_model=256
z_emb=torch.nn.Embedding(122, d_model, padding_idx=120)
pos_emb=torch.nn.Embedding(N+1, d_model)  # N is for PAD coordinate

h = z_emb(Z) + pos_emb(tokens[...,1].long()) + pos_emb(tokens[...,2].long()) + pos_emb(tokens[...,3].long())
print("Embedded:", h.shape, h.dtype)
PY
```

### shape/dtype/PAD比率/Z分布の簡易チェック
```bash
python - << 'PY'
import json
import numpy as np
from pathlib import Path
out_dir = Path("data/processed/apt_demo_zns_box14p5_res0p5_nmax550")

train = np.load(out_dir/"train.npy", mmap_mode="r")
val   = np.load(out_dir/"val.npy",   mmap_mode="r")
test  = np.load(out_dir/"test.npy",  mmap_mode="r")

print("train:", train.shape, train.dtype)
print("val  :", val.shape, val.dtype)
print("test :", test.shape, test.dtype)

with open(out_dir/"manifest.json","r",encoding="utf-8") as f:
    mf = json.load(f)
print("N (derived):", mf["spec"]["N"], " (expect 29 for 14.5/0.5)")
print("PAD token:", mf["spec"]["special_tokens"]["PAD"])

PAD_Z = mf["spec"]["special_tokens"]["PAD"][0]

# PAD率（train先頭100件で）
x = train[:100]
pad_mask = (x[:,:,0] == PAD_Z)
print("PAD ratio (train first100):", pad_mask.mean())

# Z分布（train先頭100件）
z = x[:,:,0].reshape(-1)
uniq, cnt = np.unique(z, return_counts=True)
top = sorted(zip(uniq.tolist(), cnt.tolist()), key=lambda t: t[1], reverse=True)[:10]
print("Top Z (train first100):", top)
PY
```

### バッチ確認
目的：Datasetが正しく動いているかの「品質チェック」。
到達条件：N=29 / PAD coords==N / 非PAD coords範囲OK / batch shape OK が出る。
```bash
python scripts/quicklook_apt_batch.py \
  --data-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
  --split train \
  --batch-size 64 \
  --num-workers 2
```

出力例
```bash
=== quicklook APT batch ===
split: train
manifest N=29, nmax=550
batch: (64, 550, 4), dtype=torch.uint8
PAD coord == N: True
non-PAD coords in [0..N-1]: True
nonPAD tokens/sample: mean=224.80, min=213, max=233
empty_ratio among nonPAD tokens: 0.3341
```

### 入力層(Embedding)実装
目的:`token[B,550,4]`を`x[B,550,256]`に変換
到達条件:PAD含む入力でNaNなし、shape一致

1. ファイル追加
- `src/mivox/models/apt_input.py`
- `src/mivox/models/__init__.py`

### 最小MLMで損失まで
目的:「モデルに食わせる」= Embedding -> Encoder -> Head -> Loss をつなげる
到達条件:lossが出る、`backward()`が通る

1. ファイル追加
- `scripts/pretrain_apt_mlm.py`

2. まずは200step(到達条件:loss/accが表示される)
```bash
python scripts/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
  --batch-size 64 \
  --max-steps 200 \
  --log-every 20 \
  --eval-every 100 \
  --seed 0
```

### 過学習テスト(最重要のデバッグ手順)
目的:実装が正しいなら「小データで損失が下がる」はず
到達条件:`--overfit-n 128`でlossがはっきり下がる

```bash
python scripts/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
  --overfit-n 128 \
  --batch-size 64 \
  --max-steps 500 \
  --log-every 20 \
  --eval-every 100 \
  --seed 0
```
