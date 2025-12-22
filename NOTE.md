# 同期コマンド
1. 自PC -> 他PC
```bash
rsync -avh --progress /home/khirai_01/projects/voxel_trans/ hirai@10.10.51.187:/home/hirai/projects/voxel_trans/
```

2. 他PC -> 自PC
```bash
rsync -avh --progress   hirai@10.10.51.187:/home/hirai/projects/voxel_trans/   /home/khirai_01/projects/voxel_trans/
```


# note

## APT配列とは何か
- 1トークン = `(Z, nx, ny, nz)` の4要素
  - `Z`: 原子番号（atomic number）
  - `nx, ny, nz`: 立方体内の離散格子インデックス（`0 ... N-1`）
- dtype: `uint8`
- 1サンプル（= 1つの中心原子周りの局所環境）
  - shape = `[NMAX, 4]`
  - 実トークン数が少ない場合は `[PAD]` で埋める

例：
~~~csharp
[
  [16, 14, 14, 14],   # S at center-like voxel
  [30, 15, 14, 14],   # Zn neighbor
  [ 0, 13, 14, 14],   # Empty token
  ...
  [120, 29, 29, 29],  # PAD
  [120, 29, 29, 29],  # PAD
]
~~~

ここで `N=29` なので、`PAD` の座標は `(29,29,29)`（= `N`）として扱う。

---

## APT配列 -> 256次元表現への変換

入力：
- `tokens_u8`: `[B, NMAX, 4] uint8`

取り出し：
- `Z  = tokens[..., 0].long()`
- `nx = tokens[..., 1].long()`
- `ny = tokens[..., 2].long()`
- `nz = tokens[..., 3].long()`

Embedding（概念）：
- `z_emb    = Embedding(z_vocab, d_model)(Z)`
- `x_emb    = Embedding(N+1, d_model)(nx)`
- `y_emb    = Embedding(N+1, d_model)(ny)`
- `zpos_emb = Embedding(N+1, d_model)(nz)`
- `pos_emb  = x_emb + y_emb + zpos_emb`
- `out      = z_emb + pos_emb`

結果：
- `out` は `[B, NMAX, 256]`（`d_model=256`の場合）

---

## 「APT配列が256次元」ではない理由
APT配列は保存形式が `uint8` で、意味としては以下の **カテゴリ（離散値）** を持つ。

- “原子種ID（Z）”
- “格子セルID（nx, ny, nz）”

これらはそのまま `float` にしても Transformer が期待する「連続特徴量」にはならないため、**Embedding によって実数ベクトル空間へ写像**する。

つまり、

- APT配列：トークンID列（離散）
- 256次元：トークン埋め込み後の特徴量（連続）

という対応関係。

---

## 具体例：train.npy は何を持っているか
`train.npy` は

- shape: `[16000, 550, 4]`
- dtype: `uint8`

で、意味は

- 16000 サンプル
- 各サンプルは 550 個のトークン
- 各トークンは `(Z, nx, ny, nz)` の4要素

学習時の典型フロー：

- `[B, 550, 4] uint8`
  ↓ CrystalInputLayer（Embedding）
- `[B, 550, 256] float32`
  ↓ Transformer Encoder
- `[B, 550, 256] float32`（文脈表現）
  ↓ Head
- 予測（例：Z の分類 logits `[B, 550, z_vocab]`）

---

## 最小コード例：shape / range / embedding の確認
~~~bash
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
print("Z range :", int(Z.min()), int(Z.max()))
print("nx range:", int(nx.min()), int(nx.max()))

# Dummy embedding: z(0..121), pos(0..N)
d_model=256
z_emb=torch.nn.Embedding(122, d_model, padding_idx=120)
pos_emb=torch.nn.Embedding(N+1, d_model)  # N is for PAD coordinate

h = (
    z_emb(Z)
    + pos_emb(tokens[...,1].long())
    + pos_emb(tokens[...,2].long())
    + pos_emb(tokens[...,3].long())
)
print("Embedded:", h.shape, h.dtype)
PY
~~~

---

## shape / dtype / PAD比率 / Z分布の簡易チェック
~~~bash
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
~~~

---

## バッチ確認
目的：Dataset が正しく動いているかの「品質チェック」。  
到達条件：`N=29` / `PAD coords == N` / 非PAD座標範囲OK / batch shape OK が出る。

~~~bash
python scripts/quicklook_apt_batch.py \
  --data-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
  --split train \
  --batch-size 64 \
  --num-workers 2
~~~

出力例：
~~~bash
=== quicklook APT batch ===
split: train
manifest N=29, nmax=550
batch: (64, 550, 4), dtype=torch.uint8
PAD coord == N: True
non-PAD coords in [0..N-1]: True
nonPAD tokens/sample: mean=224.80, min=213, max=233
empty_ratio among nonPAD tokens: 0.3341
~~~

---

## 入力層（Embedding）実装
目的：`token[B, 550, 4]` を `x[B, 550, 256]` に変換  
到達条件：PAD 含む入力で NaN なし、shape 一致

ファイル追加：
- `src/mivox/models/apt_input.py`
- `src/mivox/models/__init__.py`

---

## 最小MLMで損失まで
目的：「モデルに食わせる」= Embedding -> Encoder -> Head -> Loss をつなげる  
到達条件：loss が出る、`backward()` が通る

ファイル追加：
- `scripts/pretrain_apt_mlm.py`

まずは 200 step（到達条件：loss/acc が表示される）
~~~bash
python scripts/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
  --batch-size 64 \
  --max-steps 200 \
  --log-every 20 \
  --eval-every 100 \
  --seed 0
~~~

---

## 過学習テスト（最重要のデバッグ手順）
目的：実装が正しいなら「小データで損失が下がる」はず  
到達条件：`--overfit-n 128` で loss がはっきり下がる

~~~bash
python scripts/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
  --overfit-n 128 \
  --batch-size 64 \
  --max-steps 500 \
  --log-every 20 \
  --eval-every 100 \
  --seed 0
~~~

---

# zinc blende と wurtzite の違い関連

## 結晶構造の分類（最も重要な要点）
- **zinc blende（閃亜鉛鉱型, ZnS の立方晶）**
  - 結晶系：立方晶（cubic）
  - 典型空間群：`F-43m`（しばしばこの表記で言及される）
  - アニオン/カチオンが **四面体（tetrahedral）配位**で結合
  - 積層様式：**ABCABC...（cubic close-packed / fcc 系）**

- **wurtzite（ウルツ鉱型, ZnS の六方晶）**
  - 結晶系：六方晶（hexagonal）
  - 典型空間群：`P63mc`
  - 同様に **四面体配位**（局所配位は似ている）
  - 積層様式：**ABAB...（hexagonal close-packed / hcp 系）**

## “局所は似ているが、積層が違う” という理解
- 両者は「最近接の四面体配位」という **局所環境**は近い
- 違いは主に、四面体の連なり方（積層順序）＝ **中距離〜長距離秩序**
- そのため、局所環境だけを見ている表現（例：小さめのクロップ）だと見分けが難しくなることがある

## APTトークン列（局所環境表現）に対する示唆
- クロップの箱が小さい／NMAX が小さい：
  - zinc blende と wurtzite の差（積層差）が入りにくい
  - どちらも「四面体配位っぽい」トークン分布になりやすい
- クロップを大きくする／トークン数を増やす／位置埋め込みを強化：
  - 積層順序の差が統計的に入りやすくなる
- モデルが学習している“差”が
  - 原子種（Z）由来なのか
  - 配位（局所）由来なのか
  - 積層（中長距離）由来なのか
  を切り分けるには、箱サイズ・NMAX・マスク戦略の比較が有効
