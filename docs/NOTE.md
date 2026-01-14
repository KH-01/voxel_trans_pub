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


# APT Project Onboarding Note

## 1. プロジェクト概要 (Overview)

### 目的
本プロジェクトは **「Atomic Positional Transformer (APT)」** の実装・検証を行うための研究開発環境です。
結晶構造の局所化学環境（Local Chemical Environment）をボクセルグリッド上の離散トークンとして表現し、Transformerモデルを用いて自己回帰的に生成することを目的としています。

### 基本コンセプト
- **ボクセル化 (Voxelization)**: 結晶構造（原子位置）を連続値ではなく、離散的なグリッドインデックス `(nx, ny, nz)` に変換します。
- **APT配列**: 各ボクセルを `(原子番号Z, nx, ny, nz)` の4要素トークンとして表現し、これを並べたシーケンスを学習対象とします。
- **Transformer**: BERT/GPTライクなTransformerモデルを用い、マスクされた原子の予測（MLM: Masked Language Modeling）や、新規原子の逐次生成を行います。

---

## 2. 環境構築 (Setup from Scratch)

### 必須要件
- **Python**: 3.8 以上推奨
- **CUDA**: 学習を高速化する場合（必須ではありませんが推奨）

### 依存ライブラリのインストール
プロジェクトルートで以下のコマンドを実行し、必要なライブラリをインストールしてください。

```bash
pip install -r requirements.txt
```
主な依存ライブラリ: `torch`, `ase`, `numpy`, `scipy`, `plotly`, `pandas`

### ディレクトリ構成
```
APT_Project/
├── src/                  # ソースコード
│   ├── config.py         # ハイパーパラメータ・定数定義
│   ├── model.py          # APTモデル定義 (Transformer)
│   ├── dataset.py        # データセット定義 (ASE連携・augment)
│   ├── trainer.py        # 学習ループ
│   ├── create_data.py    # データ生成スクリプト
│   └── visualize_results.py # 可視化スクリプト
├── data/                 # データディレクトリ
│   └── cif/              # CIFファイル格納場所
├── notebooks/            # Jupyter Notebook
│   └── generation_lab.ipynb # 実験・可視化用ノートブック
├── results/              # 実験結果出力先
└── main.py               # CLIエントリーポイント
```

---

## 3. 実装の歩みとワークフロー (Workflow)

このプロジェクトは以下の順序で実行・実験できるよう設計されています。

### Step 1: データの準備 (Data Preparation)
初期状態では `data/cif` は空です。以下のコマンドで学習用データ（ZnS: 閃亜鉛鉱・ウルツ鉱）を自動生成します。

```bash
python main.py --mode setup
```
実行後、`data/cif/` に `ZnS_zincblende.cif` 等が生成されます。
※ 独自のCIFファイルを使用する場合は、このディレクトリに配置してください。

### Step 2: モデル設定 (Configuration)
`src/config.py` にモデルや学習のハイパーパラメータが集約されています。学習前に確認・編集します。

- `N_MAX`: 1サンプルあたりの最大トークン数 (デフォルト: 550)
- `BOX_SIZE`: 切り出す局所領域のサイズ (Å)
- `D_MODEL`, `NHEAD`, `NUM_LAYERS`: Transformerのアーキテクチャ設定
- `DATA_DIR`: データのパス

### Step 3: 学習 (Training)
生成したデータを用いてモデルを学習させます。

```bash
python main.py --mode train --data_dir data/cif
```
- 学習ログは標準出力に表示されます。
- チェックポイントは `apt_checkpoint_epoch_X.pth` として保存されます。

### Step 4: 可視化とレポート (Visualization)
学習結果や生成された構造を可視化します。

**コマンドラインからのレポート生成:**
```bash
python main.py --mode visualize
```
`results/report.html` が生成され、ブラウザで学習曲線と3D結晶構造を確認できます。


---

## 4. 現在のステータス (Current Status)

### 実装完了機能
- **モデル**: `TransformerEncoder` をベースとした `APT` モデル、`CrystalInputLayer/Decoder`。
- **データ**: `ASE` を用いたCIF読み込み、回転・ボクセル化を含む `APTDataset`。
- **学習**: マスキング（MLM）による事前学習ループ。
- **生成**: 自己回帰的な原子生成ロジック (`generate_step_nadd`)。
- **可視化**: `Plotly` を用いた3D構造可視化と学習レポート生成。

### 今後の展望
- **対応元素の拡大**: 現在はZnSメインですが、他の結晶構造への適用。
- **生成精度の向上**: 学習パラメータのチューニングやデータ拡充。
- **条件付き生成**: 特定の組成や格子定数を条件とした生成の実装。
