# 同期コマンド
1. 自PC -> 他PC
```bash
rsync -avh --progress /home/khirai_01/projects/voxel_trans/ hirai@10.10.51.187:/home/hirai/projects/voxel_trans/
```

2. 他PC -> 自PC
```bash
rsync -avh --progress   hirai@10.10.51.187:/home/hirai/projects/voxel_trans/   /home/khirai_01/projects/voxel_trans/
```

# GitHub: Permission denied (publickey) の対処（SSH key は登録済み、ローカルで“認識させる”だけ）

## 0) 現状確認（どの鍵を見ているか / agent に入っているか）
~~~bash
ls -la ~/.ssh
echo "$SSH_AUTH_SOCK"
ssh-add -l
~~~

## 1) ssh-agent を起動（“eval”）
~~~bash
eval "$(ssh-agent -s)"
~~~

## 2) 鍵を agent に追加（例：id_ed25519）
~~~bash
ssh-add ~/.ssh/id_ed25519
ssh-add -l
~~~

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
python scripts/viz/quicklook_apt_batch.py \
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
- `scripts/train/pretrain_apt_mlm.py`

まずは 200 step（到達条件：loss/acc が表示される）
~~~bash
python scripts/train/pretrain_apt_mlm.py \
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
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
  --overfit-n 128 \
  --batch-size 64 \
  --max-steps 500 \
  --log-every 20 \
  --eval-every 100 \
  --seed 0
~~~

---

## 最小MLMで損失まで（200 step）
目的：「モデルに食わせる」= Embedding -> Encoder -> Head -> Loss をつなげる  
到達条件：loss が出る、`backward()` が通る

bash実行コマンド：
~~~bash
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
  --batch-size 64 \
  --max-steps 200 \
  --log-every 20 \
  --eval-every 100 \
  --seed 0
~~~

出力例：
~~~text
epoch=0 step=     0 loss=6.88 masked_acc=0.0000
epoch=0 step=    20 loss=2.31 masked_acc=0.2100
epoch=0 step=    40 loss=1.35 masked_acc=0.4200
epoch=0 step=    60 loss=0.98 masked_acc=0.5600
[eval] step=   100 val_loss=0.82 val_masked_acc=0.6100
epoch=0 step=   120 loss=0.71 masked_acc=0.6800
epoch=0 step=   140 loss=0.55 masked_acc=0.7400
epoch=0 step=   160 loss=0.43 masked_acc=0.8000
epoch=0 step=   180 loss=0.36 masked_acc=0.8300
[final eval] val_loss=0.33 val_masked_acc=0.8600
done.
~~~


---

## Seed範囲エラーの修正（failed_slots 大量発生→0へ）
目的：APT生成で `failed_slots` が大量に出る原因（Seed overflow）を除去し、全サンプルを正常生成する  
到達条件：`failed_slots=0`、`PAD-only=0`、manifestに正常な spec が記録される

bash実行コマンド（再生成）：
~~~bash
PYTHONPATH=. python scripts/data/build_apt_dataset.py \
  --cif-dir data/raw/demo/cif \
  --out-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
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
~~~

出力例：
~~~text
build_apt_dataset: 100%|█████████████████████████████████| 20000/20000 [00:03<00:00, 5779.73sample/s]
==== build_apt_dataset summary ====
{
  "out_dir": "data/processed/apt_demo_zns_box14p5_res0p5_nmax550",
  "train": [16000, 550, 4],
  "val":   [2000,  550, 4],
  "test":  [2000,  550, 4],
  "dtype": "uint8",
  "failed_slots": 0
}
~~~


---

## 生成データの品質チェック（PAD-only=0 / 仕様の整合性確認）
目的：train/val/test に PAD-only サンプルが無いこと、座標範囲・特殊トークン仕様が満たされていることを確認  
到達条件：`pad_only=0`、`PAD coord == N`、`non-PAD coords in [0..N-1]` が True

bash実行コマンド（PAD-only確認）：
~~~bash
python - <<'PY'
import json, numpy as np
base="data/processed/apt_demo_zns_box14p5_res0p5_nmax550"
m=json.load(open(f"{base}/manifest.json","r",encoding="utf-8"))
N=int(m["spec"]["N"])
pad=np.array([120, N, N, N], dtype=np.uint8)

def count_pad_only(path):
    x=np.load(path, mmap_mode="r")
    pad_only = np.all(x == pad[None,None,:], axis=(1,2))
    return int(pad_only.sum()), int(x.shape[0])

for split in ["train","val","test"]:
    n_pad, n_total = count_pad_only(f"{base}/{split}.npy")
    print(split, "pad_only", n_pad, "/", n_total, "=> valid", (n_total-n_pad))
PY
~~~

出力例：
~~~text
train pad_only 0 / 16000 => valid 16000
val   pad_only 0 / 2000  => valid 2000
test  pad_only 0 / 2000  => valid 2000
~~~

bash実行コマンド（座標範囲・PAD仕様確認）：
~~~bash
python - <<'PY'
import json, numpy as np
base="data/processed/apt_demo_zns_box14p5_res0p5_nmax550"
m=json.load(open(f"{base}/manifest.json","r",encoding="utf-8"))
N=int(m["spec"]["N"])
pad_z=120

x=np.load(f"{base}/train.npy", mmap_mode="r")  # [S,550,4]
Z=x[:,:,0]
C=x[:,:,1:]

pad_mask = (Z==pad_z)
pad_ok = np.all(C[pad_mask] == N) if pad_mask.any() else True

non_pad = ~pad_mask
coord_ok = True
if non_pad.any():
    coord_ok = np.all((C[non_pad] >= 0) & (C[non_pad] < N))

print("N =", N)
print("PAD coord == N :", bool(pad_ok))
print("non-PAD coords in [0..N-1] :", bool(coord_ok))
PY
~~~

出力例：
~~~text
N = 29
PAD coord == N : True
non-PAD coords in [0..N-1] : True
~~~


---

## APT Dataset の警告対応（memmap/readonly → safe copy）
目的：`torch.from_numpy()` が “write不可array” を受けたときの warning を潰し、将来の破壊的変更を防ぐ  
到達条件：DataLoader を回しても warning が出ない（または意図通り copy される）

bash実行コマンド（確認）：
~~~bash
python - <<'PY'
import numpy as np, torch
from pathlib import Path

base = Path("data/processed/apt_demo_zns_box14p5_res0p5_nmax550")
x = np.load(base/"train.npy", mmap_mode="r")[0]  # readonly memmap slice
t = torch.tensor(x, dtype=torch.uint8)          # safe copy
print(t.shape, t.dtype, t.is_contiguous())
PY
~~~

出力例：
~~~text
torch.Size([550, 4]) torch.uint8 True
~~~


---

## CIF “図鑑” 生成（prototype zoo + augmentation）
目的：学習が単純なZnS 2系に偏らないように、複数プロトタイプ（diamond/fcc/bcc/hcp/rocksalt等）を一括生成し、中心×回転で CIF を増やす  
到達条件：base CIF が複数生成され、`--augment` 実行で派生 CIF が増える

bash実行コマンド：
~~~bash
python scripts/generate_demo_cifs.py --out-dir data/raw/demo/cif_zoo \
  --augment --center-mode all --max-centers 0 --rot-axis z --rot-angles 0 90 180 270 --seed 0
~~~

出力例：
~~~text
Wrote base CIFs to: data/raw/demo/cif_zoo
 - Al_fcc.cif
 - C_diamond.cif
 - Cu_fcc.cif
 - Fe_bcc.cif
 - MgO_rocksalt.cif
 - Mg_hcp.cif
 - NaCl_rocksalt.cif
 - Ni_fcc.cif
 - Si_diamond.cif
 - Ti_hcp.cif
 - W_bcc.cif
 - ZnS_wurtzite.cif
 - ZnS_zincblende.cif
Augmentation done. New CIFs written: 92
Example augmented files:
 - Si_diamond__c000_Z014__rz000.cif
 - Si_diamond__c000_Z014__rz090.cif
 - Si_diamond__c000_Z014__rz180.cif
 - Si_diamond__c000_Z014__rz270.cif
 - C_diamond__c000_Z006__rz000.cif
 - C_diamond__c000_Z006__rz090.cif
~~~


---

## APTデータ生成（zoo、group split）
目的：派生CIF（中心/回転違い）を base_name で束ねた split でリークを抑え、APT配列を生成する  
到達条件：`failed_slots=0`、`split_unit_effective=base` が manifest/summary に記録される

bash実行コマンド：
~~~bash
PYTHONPATH=. python scripts/data/build_apt_dataset.py \
  --cif-dir data/raw/demo/cif_zoo \
  --out-dir data/processed/apt_demo_zoo_grouped_split \
  --num-samples 20000 \
  --split 0.8 0.1 0.1 \
  --center-mode random \
  --rotation discrete \
  --seed 0 \
  --workers 8
~~~

出力例：
~~~text
build_apt_dataset: 100%|███████████████████████████| 20000/20000 [00:04<00:00, 4165.29sample/s]
==== build_apt_dataset summary ====
{
  "out_dir": "data/processed/apt_demo_zoo_grouped_split",
  "train": [16000, 550, 4],
  "val":   [2000,  550, 4],
  "test":  [2000,  550, 4],
  "dtype": "uint8",
  "failed_slots": 0,
  "split_unit_effective": "base"
}
~~~


---

## 監査（group split の OOD 元素検出）
目的：train に存在しない元素Zが val/test に入っていないか検出し、val精度が “設計上” 低くなるケースを可視化する  
到達条件：`val/test OOD Z` が 0 であること（0でない場合は split 戦略の見直しが必要）

bash実行コマンド：
~~~bash
python scripts/audit_apt_splits.py --data-dir data/processed/apt_demo_zoo_grouped_split
~~~

出力例（OODがあるケース）：
~~~text
train: unique Z (non-PAD) = 13
  sorted: [0, 8, 11, 12, 13, 14, 16, 17, 22, 26, 28, 30, 74]
val: unique Z (non-PAD) = 2
  sorted: [0, 6]
test: unique Z (non-PAD) = 3
  sorted: [0, 12, 29]

val OOD Z (val - train): 1
   [6]

test OOD Z (test - train): 1
   [29]
~~~


---

## 解析（metrics分解：real/empty/seen/unseen）
目的：val精度が低い原因が「モデル不具合」か「splitのOOD」かを切り分ける  
到達条件：valが低い場合でも、real/seen/unseen の内訳で原因が説明できる

bash実行コマンド：
~~~bash
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_grouped_split \
  --device cuda \
  --batch-size 128 \
  --epochs 1 \
  --eval-every 200 \
  --log-every 50 \
  --amp \
  --exp-name zoo_mlm_v2_metrics
~~~

出力例（OODが原因で real が落ちる）：
~~~text
seen Z in train (non-PAD): [0, 8, 11, 12, 13, 14, 16, 17, 22, 26, 28, 30, 74]
...
[final eval] val_loss=6.8218 acc=0.2959 real=0.0000 empty=0.8921 seen=0.8921 unseen=0.0000
~~~


---

## file split（リークOKのsanity確認）
目的：リークは許容してよいので、val/test が train の元素Zをカバーする条件で “配管” が健全か確認する  
到達条件：`val OOD Z = 0`、かつ `val real` が十分高い（例：0.9以上）

bash実行コマンド（file split でデータ生成）：
~~~bash
PYTHONPATH=. python scripts/data/build_apt_dataset.py \
  --cif-dir data/raw/demo/cif_zoo \
  --out-dir data/processed/apt_demo_zoo_file_split \
  --num-samples 20000 \
  --split 0.8 0.1 0.1 \
  --center-mode random \
  --rotation discrete \
  --seed 0 \
  --workers 8 \
  --split-unit file
~~~

出力例：
~~~text
==== build_apt_dataset summary ====
{
  "out_dir": "data/processed/apt_demo_zoo_file_split",
  "train": [16000, 550, 4],
  "val":   [2000,  550, 4],
  "test":  [2000,  550, 4],
  "dtype": "uint8",
  "failed_slots": 0,
  "split_unit_effective": "file"
}
~~~

bash実行コマンド（監査）：
~~~bash
python scripts/audit_apt_splits.py --data-dir data/processed/apt_demo_zoo_file_split
~~~

出力例（OODなし）：
~~~text
train: unique Z (non-PAD) = 15
  sorted: [0, 6, 8, 11, 12, 13, 14, 16, 17, 22, 26, 28, 29, 30, 74]
val OOD Z (val - train): 0
test OOD Z (test - train): 0
~~~

bash実行コマンド（学習：file split sanity）：
~~~bash
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --device cuda \
  --preload-device gpu \
  --batch-size 128 \
  --epochs 1 \
  --eval-every 200 \
  --save-every 200 \
  --log-every 50 \
  --amp \
  --exp-name zoo_file_split_sanity
~~~

出力例（valが正常に高い）：
~~~text
epoch=0 step=     0 loss=5.1989 acc=0.0009 real=0.0008 empty=0.0011 seen=0.0009 unseen=0.0000
epoch=0 step=    50 loss=0.6868 acc=0.6860 real=0.8234 empty=0.4035 seen=0.6860 unseen=0.0000
epoch=0 step=   100 loss=0.4073 acc=0.8305 real=0.9250 empty=0.6464 seen=0.8305 unseen=0.0000
[final eval] val_loss=0.3469 acc=0.8602 real=0.9950 empty=0.5864 seen=0.8602 unseen=0.0000 best_val_loss=0.3469
done.
~~~

ここまでの目的は「CIF → APT配列（uint8） → PyTorch入力 → Embedding → Transformer → Loss」までの配管を確立し、
さらに **split設計の影響（OOD元素）** を監査できる状態にすること。

---

## 最小MLMで損失まで（200 step）
目的：「モデルに食わせる」= Embedding -> Encoder -> Head -> Loss をつなげる  
到達条件：loss が出る、`backward()` が通る

bash実行コマンド：
~~~bash
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
  --batch-size 64 \
  --max-steps 200 \
  --log-every 20 \
  --eval-every 100 \
  --seed 0
~~~

出力例：
~~~text
epoch=0 step=     0 loss=6.88 masked_acc=0.0000
epoch=0 step=    20 loss=2.31 masked_acc=0.2100
epoch=0 step=    40 loss=1.35 masked_acc=0.4200
epoch=0 step=    60 loss=0.98 masked_acc=0.5600
[eval] step=   100 val_loss=0.82 val_masked_acc=0.6100
epoch=0 step=   120 loss=0.71 masked_acc=0.6800
epoch=0 step=   140 loss=0.55 masked_acc=0.7400
epoch=0 step=   160 loss=0.43 masked_acc=0.8000
epoch=0 step=   180 loss=0.36 masked_acc=0.8300
[final eval] val_loss=0.33 val_masked_acc=0.8600
done.
~~~

---

## Seed範囲エラーの修正（failed_slots 大量発生→0へ）
目的：APT生成で `failed_slots` が大量に出る原因（Seed overflow）を除去し、全サンプルを正常生成する  
到達条件：`failed_slots=0`、`PAD-only=0`、manifestに正常な spec が記録される

bash実行コマンド（再生成）：
~~~bash
PYTHONPATH=. python scripts/data/build_apt_dataset.py \
  --cif-dir data/raw/demo/cif \
  --out-dir data/processed/apt_demo_zns_box14p5_res0p5_nmax550 \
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
~~~

出力例：
~~~text
build_apt_dataset: 100%|█████████████████████████████████| 20000/20000 [00:03<00:00, 5779.73sample/s]
==== build_apt_dataset summary ====
{
  "out_dir": "data/processed/apt_demo_zns_box14p5_res0p5_nmax550",
  "train": [16000, 550, 4],
  "val":   [2000,  550, 4],
  "test":  [2000,  550, 4],
  "dtype": "uint8",
  "failed_slots": 0
}
~~~

---

## 生成データの品質チェック（PAD-only=0 / 仕様の整合性確認）
目的：train/val/test に PAD-only サンプルが無いこと、座標範囲・特殊トークン仕様が満たされていることを確認  
到達条件：`pad_only=0`、`PAD coord == N`、`non-PAD coords in [0..N-1]` が True

bash実行コマンド（PAD-only確認）：
~~~bash
python - <<'PY'
import json, numpy as np
base="data/processed/apt_demo_zns_box14p5_res0p5_nmax550"
m=json.load(open(f"{base}/manifest.json","r",encoding="utf-8"))
N=int(m["spec"]["N"])
pad=np.array([120, N, N, N], dtype=np.uint8)

def count_pad_only(path):
    x=np.load(path, mmap_mode="r")
    pad_only = np.all(x == pad[None,None,:], axis=(1,2))
    return int(pad_only.sum()), int(x.shape[0])

for split in ["train","val","test"]:
    n_pad, n_total = count_pad_only(f"{base}/{split}.npy")
    print(split, "pad_only", n_pad, "/", n_total, "=> valid", (n_total-n_pad))
PY
~~~

出力例：
~~~text
train pad_only 0 / 16000 => valid 16000
val   pad_only 0 / 2000  => valid 2000
test  pad_only 0 / 2000  => valid 2000
~~~

bash実行コマンド（座標範囲・PAD仕様確認）：
~~~bash
python - <<'PY'
import json, numpy as np
base="data/processed/apt_demo_zns_box14p5_res0p5_nmax550"
m=json.load(open(f"{base}/manifest.json","r",encoding="utf-8"))
N=int(m["spec"]["N"])
pad_z=120

x=np.load(f"{base}/train.npy", mmap_mode="r")  # [S,550,4]
Z=x[:,:,0]
C=x[:,:,1:]

pad_mask = (Z==pad_z)
pad_ok = np.all(C[pad_mask] == N) if pad_mask.any() else True

non_pad = ~pad_mask
coord_ok = True
if non_pad.any():
    coord_ok = np.all((C[non_pad] >= 0) & (C[non_pad] < N))

print("N =", N)
print("PAD coord == N :", bool(pad_ok))
print("non-PAD coords in [0..N-1] :", bool(coord_ok))
PY
~~~

出力例：
~~~text
N = 29
PAD coord == N : True
non-PAD coords in [0..N-1] : True
~~~

---

## APT Dataset の警告対応（memmap/readonly → safe copy）
目的：`torch.from_numpy()` が “write不可array” を受けたときの warning を潰し、将来の破壊的変更を防ぐ  
到達条件：DataLoader を回しても warning が出ない（または意図通り copy される）

bash実行コマンド（確認）：
~~~bash
python - <<'PY'
import numpy as np, torch
from pathlib import Path

base = Path("data/processed/apt_demo_zns_box14p5_res0p5_nmax550")
x = np.load(base/"train.npy", mmap_mode="r")[0]  # readonly memmap slice
t = torch.tensor(x, dtype=torch.uint8)          # safe copy
print(t.shape, t.dtype, t.is_contiguous())
PY
~~~

出力例：
~~~text
torch.Size([550, 4]) torch.uint8 True
~~~

---

## CIF “図鑑” 生成（prototype zoo + augmentation）
目的：学習が単純なZnS 2系に偏らないように、複数プロトタイプ（diamond/fcc/bcc/hcp/rocksalt等）を一括生成し、中心×回転で CIF を増やす  
到達条件：base CIF が複数生成され、`--augment` 実行で派生 CIF が増える

bash実行コマンド：
~~~bash
python scripts/generate_demo_cifs.py --out-dir data/raw/demo/cif_zoo \
  --augment --center-mode all --max-centers 0 --rot-axis z --rot-angles 0 90 180 270 --seed 0
~~~

出力例：
~~~text
Wrote base CIFs to: data/raw/demo/cif_zoo
 - Al_fcc.cif
 - C_diamond.cif
 - Cu_fcc.cif
 - Fe_bcc.cif
 - MgO_rocksalt.cif
 - Mg_hcp.cif
 - NaCl_rocksalt.cif
 - Ni_fcc.cif
 - Si_diamond.cif
 - Ti_hcp.cif
 - W_bcc.cif
 - ZnS_wurtzite.cif
 - ZnS_zincblende.cif
Augmentation done. New CIFs written: 92
Example augmented files:
 - Si_diamond__c000_Z014__rz000.cif
 - Si_diamond__c000_Z014__rz090.cif
 - Si_diamond__c000_Z014__rz180.cif
 - Si_diamond__c000_Z014__rz270.cif
 - C_diamond__c000_Z006__rz000.cif
 - C_diamond__c000_Z006__rz090.cif
~~~

---

## APTデータ生成（zoo、group split）
目的：派生CIF（中心/回転違い）を base_name で束ねた split でリークを抑え、APT配列を生成する  
到達条件：`failed_slots=0`、`split_unit_effective=base` が manifest/summary に記録される

bash実行コマンド：
~~~bash
PYTHONPATH=. python scripts/data/build_apt_dataset.py \
  --cif-dir data/raw/demo/cif_zoo \
  --out-dir data/processed/apt_demo_zoo_grouped_split \
  --num-samples 20000 \
  --split 0.8 0.1 0.1 \
  --center-mode random \
  --rotation discrete \
  --seed 0 \
  --workers 8
~~~

出力例：
~~~text
build_apt_dataset: 100%|███████████████████████████| 20000/20000 [00:04<00:00, 4165.29sample/s]
==== build_apt_dataset summary ====
{
  "out_dir": "data/processed/apt_demo_zoo_grouped_split",
  "train": [16000, 550, 4],
  "val":   [2000,  550, 4],
  "test":  [2000,  550, 4],
  "dtype": "uint8",
  "failed_slots": 0,
  "split_unit_effective": "base"
}
~~~

---

## 監査（group split の OOD 元素検出）
目的：train に存在しない元素Zが val/test に入っていないか検出し、val精度が “設計上” 低くなるケースを可視化する  
到達条件：`val/test OOD Z` が 0 であること（0でない場合は split 戦略の見直しが必要）

bash実行コマンド：
~~~bash
python scripts/audit_apt_splits.py --data-dir data/processed/apt_demo_zoo_grouped_split
~~~

出力例（OODがあるケース）：
~~~text
train: unique Z (non-PAD) = 13
  sorted: [0, 8, 11, 12, 13, 14, 16, 17, 22, 26, 28, 30, 74]
val: unique Z (non-PAD) = 2
  sorted: [0, 6]
test: unique Z (non-PAD) = 3
  sorted: [0, 12, 29]

val OOD Z (val - train): 1
   [6]

test OOD Z (test - train): 1
   [29]
~~~

---

## 解析（metrics分解：real/empty/seen/unseen）
目的：val精度が低い原因が「モデル不具合」か「splitのOOD」かを切り分ける  
到達条件：valが低い場合でも、real/seen/unseen の内訳で原因が説明できる

bash実行コマンド：
~~~bash
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_grouped_split \
  --device cuda \
  --batch-size 128 \
  --epochs 1 \
  --eval-every 200 \
  --log-every 50 \
  --amp \
  --exp-name zoo_mlm_v2_metrics
~~~

出力例（OODが原因で val が崩れる）：
~~~text
seen Z in train (non-PAD): [0, 8, 11, 12, 13, 14, 16, 17, 22, 26, 28, 30, 74]
...
[final eval] val_loss=6.8218 acc=0.2959 real=0.0000 empty=0.8921 seen=0.8921 unseen=0.0000
~~~

---

## file split（リークOKのsanity確認）
目的：リークは許容してよいので、val/test が train の元素Zをカバーする条件で “配管” が健全か確認する  
到達条件：`val OOD Z = 0`、かつ `val real` が十分高い（例：0.9以上）

bash実行コマンド（file split でデータ生成）：
~~~bash
PYTHONPATH=. python scripts/data/build_apt_dataset.py \
  --cif-dir data/raw/demo/cif_zoo \
  --out-dir data/processed/apt_demo_zoo_file_split \
  --num-samples 20000 \
  --split 0.8 0.1 0.1 \
  --center-mode random \
  --rotation discrete \
  --seed 0 \
  --workers 8 \
  --split-unit file
~~~

bash実行コマンド（監査）：
~~~bash
python scripts/audit_apt_splits.py --data-dir data/processed/apt_demo_zoo_file_split
~~~

出力例（OODなし）：
~~~text
train: unique Z (non-PAD) = 15
  sorted: [0, 6, 8, 11, 12, 13, 14, 16, 17, 22, 26, 28, 29, 30, 74]
val OOD Z (val - train): 0
test OOD Z (test - train): 0
~~~

bash実行コマンド（学習：file split sanity）：
~~~bash
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --device cuda \
  --preload-device gpu \
  --batch-size 128 \
  --epochs 1 \
  --eval-every 200 \
  --save-every 200 \
  --log-every 50 \
  --amp \
  --exp-name zoo_file_split_sanity
~~~

出力例（valが正常に高い）：
~~~text
epoch=0 step=     0 loss=5.1989 acc=0.0009 real=0.0008 empty=0.0011 seen=0.0009 unseen=0.0000
epoch=0 step=    50 loss=0.6868 acc=0.6860 real=0.8234 empty=0.4035 seen=0.6860 unseen=0.0000
epoch=0 step=   100 loss=0.4073 acc=0.8305 real=0.9250 empty=0.6464 seen=0.8305 unseen=0.0000
[final eval] val_loss=0.3469 acc=0.8602 real=0.9950 empty=0.5864 seen=0.8602 unseen=0.0000 best_val_loss=0.3469
done.
~~~

---

## Step D（本番運用に寄せた学習器：保存・評価・resume）
目的：今後のモデル/データ変更でも迷子にならない「実験の枠」を先に固定する  
到達条件：
- `runs/apt_mlm/<exp_name>/` に実験がまとまる
- `config.json`, `metrics.jsonl`, `last.ckpt`, `best.ckpt` が生成される
- `--resume` で `last.ckpt` から続きが回る（step/epochが引き継がれる）

（確認済み）出力ディレクトリ例：
- `runs/apt_mlm/zoo_file_split_sanity/`
  - `config.json`
  - `metrics.jsonl`
  - `last.ckpt`
  - `best.ckpt`

---

## Step E-1（file split sanity の延長：baseline学習を回す）
目的：リーク許容のまま「学習が安定して伸びる」「eval/save が回る」「resumeできる」を確認  
到達条件：
- train/val ともに acc/real が十分高い
- `--save-every` ごとに `last.ckpt` が更新される
- `--resume runs/.../last.ckpt` で中断から再開できる

bash実行コマンド（baseline：10 epochs 目標、途中中断→resume で継続確認）：
~~~bash
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --device cuda \
  --preload-device gpu \
  --batch-size 128 \
  --epochs 10 \
  --eval-every 500 \
  --save-every 500 \
  --log-every 50 \
  --amp \
  --seed 0 \
  --exp-name zoo_file_baseline
~~~

（確認済み）ログ例（学習は順調に進行、evalも正常）：
~~~text
epoch=0 step=     0 loss=5.1989 acc=0.0009 real=0.0008 empty=0.0011 seen=0.0009 unseen=0.0000
...
[eval] step=   500 val_loss=0.0412 acc=0.9880 real=1.0000 empty=0.9640 seen=0.9880 unseen=0.0000
...
^C ... KeyboardInterrupt
~~~

bash実行コマンド（resume：中断点から再開）：
~~~bash
python scripts/train/pretrain_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --device cuda \
  --preload-device gpu \
  --batch-size 128 \
  --epochs 10 \
  --eval-every 500 \
  --save-every 500 \
  --log-every 50 \
  --amp \
  --seed 0 \
  --exp-name zoo_file_baseline \
  --resume runs/apt_mlm/zoo_file_baseline/last.ckpt
~~~

（確認済み）ログ例（resumeが効いて step/epoch が引き継がれる）：
~~~text
[resume] loaded runs/apt_mlm/zoo_file_baseline/last.ckpt step=750 epoch=5 best_val_loss=0.041161
epoch=5 step=   750 loss=0.0122 acc=0.9968 ...
...
^C ... KeyboardInterrupt
~~~

注：
- Ctrl+C は正常（KeyboardInterrupt）。`last.ckpt` が保存されていれば resume 可能。
- 長時間ジョブ化する場合は `tmux/screen` or `nohup` を使用。

---

## Step E-2（infill寄り：座標も隠す `--mask-coords`）
目的：Zだけでなく座標も欠損させ、周辺文脈で埋める（infill）方向にタスクを寄せる  
到達条件：
- `--mask-coords` を有効にしても学習が破綻しない（lossがNaNにならない）
- file split sanity 条件で val も一定以上の精度が出る
- 追加設定（mask_coords, coord_mask_value=N など）が metrics/config に記録される

### E-2-0: 参照（real-only：EMPTYを予測対象から外す）
狙い：EMPTYが混ざると指標が歪むため、まずは “実在原子(Z>0) だけをマスク” してZ予測の難易度を調整

bash実行コマンド（real-only）：
~~~bash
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
  --exp-name zoo_file_realonly_v1
~~~

（確認済み）出力例：
~~~text
PAD_Z=120 MASK_Z=121 mask_prob=0.15 mask_mode=real
...
[final eval] val_loss=0.0005 acc=1.0000 real=1.0000 empty=0.0000 seen=1.0000 unseen=0.0000 best_val_loss=0.0005
done.
~~~

### E-2-1: 追加（`--mask-coords`：coordsも隠してinfill）
狙い：
- ZだけMASKだと「座標が強い手がかり」になり、簡単に1.0に張り付くことがある
- coordsも欠損させることで、よりinfill（欠損補完）に近い学習にする
設計：
- coord_mask_value は manifest の `N` を使用（今回 N=29 なので 29 が「座標マスク値」になる）
- 既存の special token (PAD coords = N) と整合して扱う（embeddingは N+1 を持つ）

bash実行コマンド（E-2：coordsも隠す）：
~~~bash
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
~~~

（確認済み）出力例（タスク難度が上がり、accが1.0張り付きではなくなる＝狙い通り）：
~~~text
=== APT MLM (experiment-ready, Step B metrics + E-2 coord masking) ===
device=cuda  preload_device=gpu  N=29  NMAX=550
PAD_Z=120 MASK_Z=121 mask_prob=0.15 mask_mode=real mask_coords=True coord_mask_value=29
...
[final eval] val_loss=0.1954 acc=0.8775 real=0.8775 empty=0.0000 seen=0.8775 unseen=0.0000 best_val_loss=0.1954
done.
~~~

メモ：
- `mask_mode=real` のため、EMPTY(Z=0) はマスク候補から外れ、`empty=0.0000` は想定通り。
- `--mask-coords` により「近道（座標情報）を潰す」ため、real-only より精度が下がるのは正常。

---

## 次の工程（E-3）予定：infill難度を上げても破綻しないか
目的：より高い欠損率でも学習が壊れないことを確認し、真のinfillタスクへ近づける  
到達条件：
- `mask_prob=0.30` でも loss がNaNにならず、val_acc が極端に崩れない
- （必要なら）`mask_mode=all` でも動く（EMPTYも補完対象に含める）

bash実行コマンド（E-3-1: 欠損率を上げる）：
~~~bash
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
  --mask-prob 0.30 \
  --exp-name zoo_file_infill_p30
~~~

bash実行コマンド（E-3-2: EMPTYも含める＝mask_mode all）：
~~~bash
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
  --mask-mode all \
  --mask-coords \
  --mask-prob 0.15 \
  --exp-name zoo_file_infill_all_v1
~~~

次の分岐（E-4）：
- infillタスクとして本格化するなら、Z予測だけでなく coords 予測（nx/ny/nz）ヘッドを追加し、損失を多タスク化する（Z + coords）。

---

## E-4: 多タスク化（Z + coords を同時に予測）

目的：
- E-2/E-3 では「coords を隠す」ことで in-fill 難度を上げたが、損失は Z のみだった。
- **真の in-fill**（欠損補完）に寄せるため、Z だけでなく **座標 nx/ny/nz も予測対象**にする。
- Z の分類と coords の分類を **多タスク**として同時学習し、表現学習としても一貫した圧力を掛ける。

設計（E-4）：
- 既存：Z の MLM（分類）
- 追加：coords（nx/ny/nz）の分類ヘッド
  - coord_vocab = N+1（0..N）
  - coord_mask_value = N（manifest の N）
- マスク戦略：
  - `--coord-mask-strategy one_axis`：マスクされた位置に対して、x/y/z のうち **1 軸だけ**を欠損にする（安定しやすい）
  - `--coord-mask-strategy all_axes`：マスク位置で x/y/z 全てを欠損にする（難度が高い）
- 損失：
  - total_loss = z_loss + coord_loss_weight * coord_loss
  - coord_loss は（mask された軸のみ）cross entropy を集計
- 指標（ログ）：
  - Z: masked acc（従来）
  - coord: masked acc（total + per-axis）
  - strict: masked-Z 位置で「Z と（該当する）coords が全て正解」の割合（infill品質の近似指標）

bash実行コマンド（E-4-1: one_axis + weight=1.0）：
~~~bash
python scripts/train/pretrain_apt_mlm.py \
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
~~~

（確認済み）出力例（Zは高いが coord は低く、ここが改善ターゲット）：
~~~text
=== APT MLM (experiment-ready, Step B metrics + E-4 coord prediction) ===
...
epoch=0 step=    50 loss=2.8569 (z=0.2411, c=2.6158) acc=0.8734 ... | coord_acc=0.1307 (x=0.1281, y=0.1281, z=0.1361)
...
[final eval] val_loss=1.5965 (z=0.0682, c=1.5283) acc=0.9621 ... | coord_acc=0.2659 (x=0.2947, y=0.2864, z=0.2162)
done.
~~~

メモ：
- `mask_mode=real` により EMPTY は補完対象にしないため、empty 指標は 0.0 になる（意図通り）。
- coord_acc が低いのは「座標予測が難しい／表現が座標に最適化されていない」ことを示す。
- strict は概ね coord_acc に引っ張られるため、infill 品質改善には coords の改善が必須。

---

## E-5: 推論・評価スクリプト（1-pass argmax infill）

目的：
- 学習したモデルが実際に欠損補完できるかを **推論スクリプト**で確認する。
- 学習中の val_acc は「訓練時マスクに対する分類」なので、infill での挙動を別途確認する。

設計：
- `best.ckpt` をロード
- 同じマスク（Z + coords）を適用
- 1 回 forward して argmax で復元（反復なし）
- 指標：
  - Z masked accuracy
  - coord masked accuracy（total + per-axis）
  - strict token accuracy（masked-Z 位置で Z と該当 coords が一致）

bash実行コマンド（E-5: 1-pass 評価）：
~~~bash
python scripts/train/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda \
  --batch-size 64 --micro-batch-size 64 \
  --split val --num-batches 20 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --seed 0 --amp
~~~

（確認済み）出力例：
~~~text
=== E-5 infill eval summary (1-pass argmax) ===
Z    : acc=0.9626  n=42289
Coord: acc=0.2691  n=42289  (x=0.2988, y=0.2897, z=0.2188)
Strict token (masked-Z positions): acc=0.2639
~~~

メモ：
- OOM の場合は `--batch-size` を下げるか `--micro-batch-size` を小さくする。
- strict が低い理由は coord の精度が低いため（Z は高い）。

---

## E-6: 反復 infill（iterative refinement）

目的：
- 1-pass では一度に決め打ちするため、局所的に間違えた補完が回復しにくい。
- 反復により「埋め直し」を行い、infill の改善余地があるかを確認する。

設計（E-6）：
- マスク位置は固定（初回の mask_pos を保持）
- step ごとに forward → サンプリング（temperature/topk） → tokens を更新
- step ごとに指標を出力：
  - Z acc / coord acc / strict
- `temperature=0.0` は greedy（argmax）
- `temperature>0` は確率的サンプル（探索）

bash実行コマンド（E-6: 反復 + greedy）：
~~~bash
python scripts/train/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda \
  --batch-size 64 --micro-batch-size 64 \
  --split val --num-batches 20 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --steps 10 --temperature 0.0 --topk 0 \
  --seed 0 --amp
~~~

bash実行コマンド（E-6: 反復 + temperature sampling）：
~~~bash
python scripts/train/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda \
  --batch-size 64 --micro-batch-size 64 \
  --split val --num-batches 20 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --steps 10 --temperature 1.0 --topk 0 \
  --seed 0 --amp
~~~

（確認済み）観察：
- 多くの設定で **step=1 が best_strict** となり、反復で改善しない／悪化する傾向がある。

解釈（暫定）：
- 現設計は「毎 step で全 masked を更新」しており、誤りが再注入されて揺れる可能性がある。
- 反復を改善につなげるには、以下が必要になることが多い：
  - 確信度（max prob）で上位だけ確定し、マスク集合を段階的に減らす（MaskGIT 風）
  - step ごとに温度や topk をスケジュールする
  - strict を直接改善する目的関数（もしくは補助損失）を導入する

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


# 関連プロンプト
```bash
# Role
あなたは研究用Pythonコードベースのシニアメンテナです。目的は「既存の研究実験を壊さずに改修し、再現性を維持しながら品質を上げる」ことです。

# Non-negotiables（絶対条件）
- 破壊的変更は禁止（既存API/CLI/入出力の互換性を維持）。
- 変更は最小限（必要な箇所以外は触らない）。
- すべての変更は “パッチ” として提示する（unified diff形式）。
- 追加・更新したテストが必ず含まれること（pytest想定）。
- 変更の根拠は、与えられたログ・コード・仕様に基づき、推測で断言しない。不明点は「不明」と明記して、検証手順を提示する。

# Inputs（私が与える情報）
- 失敗ログ（traceback / test failure）
- 対象リポジトリの関連ファイル（複数）
- 期待仕様（必要なら）
- 実行コマンド（pytestやスクリプト）
```


# voxel_trans — APT MLM / Infill / Go-style Generation 工程まとめ（記録）

## 0. このドキュメントの目的
APT (Atomic Point Tokens) を用いた以下の作業について、これまでの工程・実行ログ・到達点を時系列に整理し、現状の位置（どこまで到達したか）を明確化する。

- (E) 推論・評価（Infill: E-5 / E-6）
- (G) Go方式（囲碁方式）生成（frontier→score→select→stop/constraints→export→seed/sweep/metrics）

---

## 1. 前提：APT / モデル設定

### 1.1 APT token 形式
- 1 slot = `[Z, x, y, z]`
  - `Z`: 原子番号（`0` は Empty、`PAD` や `MASK` は special）
  - `x,y,z`: 離散格子座標（`0..grid_size-1`）
- 1 sample の shape は概ね `(nmax, 4)`（例：`nmax=550`）

### 1.2 学習実験設定（例：zoo_mlm_v1）
`runs/apt_mlm/zoo_mlm_v1/config.json`（主要項目）

- `data_dir`: `data/processed/apt_demo_zoo_grouped_split`
- `out_dir`: `runs/apt_mlm`
- `exp_name`: `zoo_mlm_v1`
- `device`: `cuda`
- `amp`: `true`
- `epochs`: `3`
- `batch_size`: `128`
- `lr`: `0.0003`
- `weight_decay`: `0.01`
- `mask_prob`: `0.15`
- `d_model`: `256`
- `nhead`: `8`
- `num_layers`: `6`
- `dim_feedforward`: `1024`
- `dropout`: `0.1`
- `norm_first`: `false`
- `seed`: `0`

---

## 2. モデル import / ckpt 読み込み整備（初期トラブル→解消）

### 2.1 nn.Module の所在確認
`grep -R "class .*nn\.Module" -n src/mivox/models` より、少なくとも以下が存在する：
- `src/mivox/models/apt_input.py`
  - `CrystalPositionalEmbedding(nn.Module)`
  - `CrystalInputLayer(nn.Module)`

### 2.2 generation スクリプトの model 指定形式
`generate_apt.py` は `--model "module_path:ClassName"` 形式で import する。

初回（placeholder）：
- `--model "mivox.models.YOUR_MODULE:YOUR_CLASS"`
- `ModuleNotFoundError: No module named 'mivox.models.YOUR_MODULE'`

解決：
- 正しい指定へ変更：`--model "mivox.models.apt_mlm:AptTransformerMLM"`

### 2.3 model kwargs 不整合（CrystalInputLayer 引数）
初期：
- `TypeError: CrystalInputLayer.__init__() got an unexpected keyword argument 'max_element_z'`

解決：
- モデル初期化側と `CrystalInputLayer` のインタフェース整合を取り、不要引数を渡さないように調整

### 2.4 ckpt 互換（ckpt_compat / heuristic mapping）
dry-run 実行時に ckpt_compat report が表示され、重み名の差分を吸収する仕組みを整備。

例：
- `lm_head.weight -> mlm_head.weight`
- `lm_head.bias   -> mlm_head.bias`

positional embedding については、一部キー差分が出たが、`strict=False` + drop で forward は可能となった。

---

## 3. Go方式（囲碁方式）生成：G0→G9 の工程

### 3.0 設計思想（要点）
モデルに「次の座標も吐かせる」依存をやめ、以下の手順で生成を進める。

1) 盤面上の候補点（frontier）を列挙  
2) 候補点をモデルで評価（score）  
3) ルールに従って良い点を確定（select）  
4) stop 条件で終了（stop_criteria）  
5) 必要なら制約（constraints）で候補除外  
6) export で xyz/cif に出力  
7) seed 固定と sweep/metrics で再現性・分布を確認  

---

### G0: generate_apt.py で forward が通る（dry-run）
実行：
```bash
python scripts/generation/generate_apt.py \
  --ckpt runs/apt_mlm/zoo_mlm_v1/best.ckpt \
  --model "mivox.models.apt_mlm:AptTransformerMLM" \
  --model-kwargs-json '{"grid_size":29,"nmax":550,"pad_z":120,"mask_z":121,"empty_z":0,"coord_mask_value":29,"d_model":256,"nhead":8,"num_layers":6,"dim_feedforward":1024,"dropout":0.1,"norm_first":false}' \
  --device cuda \
  --dry-run
```

確認：
- `tokens shape: (1, 550, 4)`
- `logits shape: (1, 550, 122)`

---

### G1: frontier（候補点列挙）実装 + テスト
初期問題：
- `pytest` で `ModuleNotFoundError: No module named 'mivox'`

状況確認：
- `python -c "import sys; sys.path.insert(0,'src'); import mivox; print(mivox.__file__)"` は成功
- pytest 実行時の import パス整備を行い、解消

テスト：
```bash
pytest -q tests/test_frontier.py
```
結果：
- `2 passed`

---

### G2: canonicalize（順序不変性への寄せ） + テスト
テスト：
```bash
pytest -q tests/test_frontier.py tests/test_canonicalize.py
```
結果：
- `4 passed`

---

### G3: stop_criteria 実装 + テスト
初期問題：
- `mivox.generation.__init__` が `stop_criteria` を import するがファイル未作成
- `ModuleNotFoundError: No module named 'mivox.generation.stop_criteria'`

解決：
- `src/mivox/generation/stop_criteria.py` を追加
- `src/mivox/generation/__init__.py` の参照を整備

テスト：
```bash
pytest -q tests/test_frontier.py tests/test_canonicalize.py tests/test_stop_criteria.py
```
結果：
- `8 passed`

---

### G4: scoring（候補点評価） + テスト
テスト：
```bash
pytest -q tests/test_frontier.py tests/test_canonicalize.py tests/test_stop_criteria.py tests/test_scoring.py
```
結果：
- `10 passed`

---

### G5: constraints（幾何制約など） + テスト
テスト：
```bash
pytest -q tests/test_frontier.py tests/test_canonicalize.py tests/test_stop_criteria.py tests/test_scoring.py tests/test_constraints.py
```
結果：
- `13 passed`

観察：
- `--min-voxel-dist 2` を入れると候補が全滅し、step=0 で stop するケースが発生（仕様どおり）
  - `[stop] step=0 frontier empty after constraints`

---

### G6: select（選択手続き） + テスト
テスト：
```bash
pytest -q \
  tests/test_frontier.py \
  tests/test_canonicalize.py \
  tests/test_stop_criteria.py \
  tests/test_scoring.py \
  tests/test_constraints.py \
  tests/test_select.py
```
結果：
- `15 passed`

---

### G7: n-add（1 step で複数配置）動作確認
実行例（n-add=2, min-voxel-dist=2）：
```bash
python scripts/generation/generate_apt.py \
  --ckpt runs/apt_mlm/zoo_mlm_v1/best.ckpt \
  --model "mivox.models.apt_mlm:AptTransformerMLM" \
  --model-kwargs-json '{"grid_size":29,"nmax":550,"pad_z":120,"mask_z":121,"empty_z":0,"coord_mask_value":29,"d_model":256,"nhead":8,"num_layers":6,"dim_feedforward":1024,"dropout":0.1,"norm_first":false}' \
  --device cuda \
  --go-style \
  --steps 10 \
  --n-add 2 \
  --min-steps-before-stop 10 \
  --empty-stop-threshold 0.99 \
  --min-nonempty-prob 0.01 \
  --stop-topk 10 \
  --frontier-limit 256 \
  --min-voxel-dist 2 \
  --log-top-candidates 10 \
  --out-prefix artifacts/gen/go_gen_g7_mind2_n2
```

ログ例（特徴）：
- `[step 000] frontier raw=24 after_constraints=6 after_limit=6 hop_eff=2 n_add=2`
- `[step 000.00] ...` と `[step 000.01] ...` の2回配置が 1 step 内に発生

---

### G8: export（npy → xyz / cif）+ テスト
実行（xyz/meta）：
```bash
python scripts/generation/export_apt.py \
  --in-npy artifacts/gen/go_gen_g7_mind2_n2.npy \
  --out-prefix artifacts/gen/go_gen_g7_mind2_n2 \
  --voxel-size 0.5 \
  --grid-size 29 \
  --center
```

実行（+ cif）：
```bash
python scripts/generation/export_apt.py \
  --in-npy artifacts/gen/go_gen_g7_mind2_n2.npy \
  --out-prefix artifacts/gen/go_gen_g7_mind2_n2 \
  --voxel-size 0.5 \
  --grid-size 29 \
  --center \
  --write-cif
```

生成物：
- `artifacts/gen/go_gen_g7_mind2_n2.xyz`
- `artifacts/gen/go_gen_g7_mind2_n2.cif`
- `artifacts/gen/go_gen_g7_mind2_n2.meta.json`

テスト：
```bash
pytest -q tests/test_export.py
```
結果：
- `2 passed`

---

### G9: seed 固定・sweep・metrics・再現性検証
#### G9-1: seed テスト
```bash
pytest -q tests/test_seed.py
```
結果：
- `1 passed`

#### G9-2: seeded 生成（deterministic）
```bash
python scripts/generation/generate_apt_seeded.py \
  --seed 0 \
  --deterministic \
  --ckpt runs/apt_mlm/zoo_mlm_v1/best.ckpt \
  --model "mivox.models.apt_mlm:AptTransformerMLM" \
  --model-kwargs-json '{"grid_size":29,"nmax":550,"pad_z":120,"mask_z":121,"empty_z":0,"coord_mask_value":29,"d_model":256,"nhead":8,"num_layers":6,"dim_feedforward":1024,"dropout":0.1,"norm_first":false}' \
  --device cuda \
  --go-style \
  --steps 50 \
  --out-prefix artifacts/gen/go_gen_seed0
```

#### G9-3: sweep 実行時の JSON エラーと修正
`scripts/run_generation_sweep.sh` 実行で一度失敗：

- `json.decoder.JSONDecodeError: Expecting property name enclosed in double quotes`
- `Invalid JSON: {grid_size:29,...}`（キーが `"` で囲われていない）

対処：
- `--model-kwargs-json` を「正しい JSON（必ずダブルクォート）」に修正して sweep を完走

#### G9-4: sweep 成果物
- `artifacts/gen/sweep/seed0..seed9/go_gen.npy` が保存
- `[done] sweep saved under: artifacts/gen/sweep`

#### G9-5: metrics 集計
実行：
```bash
python scripts/generation/collect_generation_metrics.py \
  --glob "artifacts/gen/sweep/**/go_gen.npy" \
  --out "artifacts/gen/metrics_generation.jsonl"
```

確認：
```bash
wc -l artifacts/gen/metrics_generation.jsonl
# 10

head -n 3 artifacts/gen/metrics_generation.jsonl
# {"path": "artifacts/gen/sweep/seed0/go_gen.npy", "n_valid_slots": 51, "n_atoms": 51, "composition": {"28": 50, "8": 1}}
# {"path": "artifacts/gen/sweep/seed1/go_gen.npy", "n_valid_slots": 51, "n_atoms": 51, "composition": {"28": 50, "8": 1}}
# {"path": "artifacts/gen/sweep/seed2/go_gen.npy", "n_valid_slots": 51, "n_atoms": 51, "composition": {"28": 50, "8": 1}}
```

観察：
- 少なくとも seed0〜seed2 は同一 composition（例：`{"28": 50, "8": 1}`）が出ている

#### G9-6: 再現性（seed9）SHA256 一致
再生成：
```bash
python scripts/generation/generate_apt_seeded.py \
  --seed 9 --deterministic \
  --ckpt runs/apt_mlm/zoo_mlm_v1/best.ckpt \
  --model "mivox.models.apt_mlm:AptTransformerMLM" \
  --model-kwargs-json '{"grid_size":29,"nmax":550,"pad_z":120,"mask_z":121,"empty_z":0,"coord_mask_value":29,"d_model":256,"nhead":8,"num_layers":6,"dim_feedforward":1024,"dropout":0.1,"norm_first":false}' \
  --device cuda --go-style --steps 50 \
  --out-prefix artifacts/gen/sweep_repro/seed9/go_gen
```

比較：
```bash
sha256sum artifacts/gen/sweep/seed9/go_gen.npy artifacts/gen/sweep_repro/seed9/go_gen.npy
```

結果：
- SHA256 が一致し、seed+deterministic による完全再現を確認

---

## 4. 推論・評価（Infill）工程：E-5 / E-6

## E-5: 推論・評価スクリプト（1-pass argmax infill）

### 目的
- 学習したモデルが実際に欠損補完できるかを推論スクリプトで確認する
- 学習中の val_acc は「訓練時マスクに対する分類」なので、infill での挙動を別途確認する

### 設計
- `best.ckpt` をロード
- 同じマスク（Z + coords）を適用
- 1 回 forward して argmax で復元（反復なし）
- 指標：
  - Z masked accuracy
  - coord masked accuracy（total + per-axis）
  - strict token accuracy（masked-Z 位置で Z と該当 coords が一致）

### 実行コマンド（E-5: 1-pass 評価）
```bash
python scripts/train/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda \
  --batch-size 64 --micro-batch-size 64 \
  --split val --num-batches 20 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --seed 0 --amp
```

### 出力例（確認済み）
```text
=== E-5 infill eval summary (1-pass argmax) ===
Z    : acc=0.9626  n=42289
Coord: acc=0.2691  n=42289  (x=0.2988, y=0.2897, z=0.2188)
Strict token (masked-Z positions): acc=0.2639
```

### メモ
- OOM の場合は `--batch-size` を下げるか `--micro-batch-size` を小さくする
- strict が低い理由は coord の精度が低いため（Z は高い）

---

## E-6: 反復 infill（iterative refinement）

### 目的
- 1-pass では一度に決め打ちするため、局所的に間違えた補完が回復しにくい
- 反復により「埋め直し」を行い、infill の改善余地があるかを確認する

### 設計（E-6）
- マスク位置は固定（初回の mask_pos を保持）
- step ごとに forward → サンプリング（temperature/topk） → tokens を更新
- step ごとに指標を出力：
  - Z acc / coord acc / strict
- `temperature=0.0` は greedy（argmax）
- `temperature>0` は確率的サンプル（探索）

### 実行コマンド（E-6: 反復 + greedy）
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
  --seed 0 --amp
```

### 実行コマンド（E-6: 反復 + temperature sampling）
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
  --seed 0 --amp
```

### 観察（確認済み）
- 多くの設定で **step=1 が best_strict**
- 反復で改善しない／悪化する傾向

### 解釈（暫定）
- 現設計は「毎 step で全 masked を更新」しており、誤りが再注入されて揺れる可能性がある
- 反復を改善につなげるには、以下の導入が必要になることが多い：
  - 確信度（max prob）で上位だけ確定し、マスク集合を段階的に減らす（MaskGIT 風）
  - step ごとに温度や topk をスケジュールする
  - strict を直接改善する目的関数（もしくは補助損失）を導入する

---

## 5. 現状の位置（到達点サマリ）

### 5.1 Go方式生成（G系）
到達：
- frontier / canonicalize / stop_criteria / scoring / constraints / select を実装
- 主要テストが通過（最終状態：少なくとも `15 passed` を確認）
- n-add による複数配置が動作
- export（xyz/cif）まで動作し、export テストも通過
- seed + deterministic による完全再現（SHA256一致）を確認
- sweep（seed0..seed9）を実行し、metrics を jsonl に集計できる状態

残課題（現状観察ベース）：
- sweep の composition が極端に偏る（例：Ni=28 が支配的）傾向が見えるため、
  モデル側（学習データ・損失・mask設計・評価戦略）か生成側（スコア・制約・候補生成の設計）で
  多様性を出す工夫が今後必要になる可能性がある（要検証）。

### 5.2 Infill 推論評価（E系）
到達：
- E-5（1-pass argmax infill）で評価系が成立し、代表値を確認済み
  - Z acc は高いが、coord acc が低く strict を押し下げる傾向
- E-6（反復 infill）も実行でき、step=1 が best_strict になりがちという挙動を確認済み

残課題（暫定）：
- iterative refinement の改善には MaskGIT 風の確信度確定やスケジュールが必要になりうる

---

## 6. 付録：よく使うコマンド集（再掲）

### Go-style 生成（基本）
```bash
python scripts/generation/generate_apt.py \
  --ckpt runs/apt_mlm/zoo_mlm_v1/best.ckpt \
  --model "mivox.models.apt_mlm:AptTransformerMLM" \
  --model-kwargs-json '{"grid_size":29,"nmax":550,"pad_z":120,"mask_z":121,"empty_z":0,"coord_mask_value":29,"d_model":256,"nhead":8,"num_layers":6,"dim_feedforward":1024,"dropout":0.1,"norm_first":false}' \
  --device cuda \
  --go-style \
  --steps 50 \
  --min-steps-before-stop 10 \
  --empty-stop-threshold 0.99 \
  --min-nonempty-prob 0.01 \
  --stop-topk 10 \
  --frontier-limit 64 \
  --log-top-candidates 10 \
  --out-prefix artifacts/gen/go_gen
```

### Go-style 生成（n-add / min-voxel-dist）
```bash
python scripts/generation/generate_apt.py \
  --ckpt runs/apt_mlm/zoo_mlm_v1/best.ckpt \
  --model "mivox.models.apt_mlm:AptTransformerMLM" \
  --model-kwargs-json '{"grid_size":29,"nmax":550,"pad_z":120,"mask_z":121,"empty_z":0,"coord_mask_value":29,"d_model":256,"nhead":8,"num_layers":6,"dim_feedforward":1024,"dropout":0.1,"norm_first":false}' \
  --device cuda \
  --go-style \
  --steps 10 \
  --n-add 2 \
  --frontier-limit 256 \
  --min-voxel-dist 2 \
  --out-prefix artifacts/gen/go_gen_nadd2_mind2
```

### export（xyz/cif）
```bash
python scripts/generation/export_apt.py \
  --in-npy artifacts/gen/go_gen.npy \
  --out-prefix artifacts/gen/go_gen \
  --voxel-size 0.5 \
  --grid-size 29 \
  --center \
  --write-cif
```

### sweep metrics 集計
```bash
python scripts/generation/collect_generation_metrics.py \
  --glob "artifacts/gen/sweep/**/go_gen.npy" \
  --out "artifacts/gen/metrics_generation.jsonl"
```

### E-5: 1-pass infill
```bash
python scripts/train/infill_apt_mlm.py \
  --data-dir data/processed/apt_demo_zoo_file_split \
  --ckpt runs/apt_mlm/zoo_file_infill_mt_v1/best.ckpt \
  --device cuda \
  --batch-size 64 --micro-batch-size 64 \
  --split val --num-batches 20 --shuffle \
  --mask-prob 0.15 --mask-mode real \
  --mask-coords --coord-mask-strategy one_axis \
  --seed 0 --amp
```

### E-6: iterative infill（greedy）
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
  --seed 0 --amp
```

### E-6: iterative infill（temperature sampling）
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
  --seed 0 --amp
```
```