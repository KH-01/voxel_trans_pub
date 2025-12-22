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

