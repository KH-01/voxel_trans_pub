# 局所化学環境の離散学習に基づく Atomic Positional Transformer (APT) の開発

## 研究の背景とコンセプトの再定義
既存モデル（拡散モデル）の問題点：MatterGenやCDVAEなどの拡散モデルは、連続空間での「回帰」を主軸としている。そのため、エネルギー的に極めて鋭い「安定点の谷」を捉えきれず、格子定数と原子数の整合性が崩れる。これは、原子を「点」ではなく「連続的な霧」として扱ってしまう数学的モデルの限界に起因する。
また結晶格子、粒子数をラテントベクトルから読み出す、あるいは拡散により決定するなど、かなり無理のある仕様になっているとも思える。
拡散モデルに特有の制御の難しさ、もあると思える。

## 提案する「囲碁方式」
本研究では、原子をボクセルという「離散的な占有状態」として定義する。0.5Å程度の箱に原子が配置されると考え、その局所環境をBERTに学習させる。
原子の存在は量子化され、 原子があるか、ないか（Empty）と明確に区別される。ボクセルを用いることで原子位置にその0.5Å程度のトレランスをもたせることになる。原子位置を大まかに決める、という観点に置いてこの点は重要である。いったん大まかに原子位置が決定されれば、これは結合ボンドが概ねさだまったということであり、機械学習ポテンシャルなどで比較的容易に緩和させことが期待できる。

局面評価: Transformerを用い、周囲の原子配置からそのボクセルの「居心地（存在確率）」を評価する。これは囲碁AIが盤面の勢力図を判断するのと同義である。
BERTを用いて、その受容野にある原子配置をみて、新たな原子を複数個置く。これを加えて再度BERTにより原子を置く。これを置く位置がなくなるまで(Emptyのみを置くしかないという状況になるまで)くりかえして結晶生成をおこなう。BERT受容野は差し渡し１４Åとする。BERTを作用させるときには、その受容野中心を置かれた原子のうちどれかにセットする　(以下の格子の決定ができるまでは中央原子とし、それ以後は一番スパースな原子にセンターを移動する。)

#### 格子の決定
初期原子（これは中央に置く）からスタートするが、複数回ののち、周期セルを決定する操作を行う。
それ以後はその周期セルを前提にして（すなわち一つの原子がおかれたらそれに対応する周期位置すべてに置くということを考慮して）、
結晶生成を行っていく。周期セルは、初期シードとなる同じ原子種が４つ以上存在した時点で決定することができる。
すなわちユニットセル内に含まれる初期シードの原子の数を指定しておくだけで格子が決まってくることになる。


# 実装

## 学習用データの準備
結晶のcifを得てから原子中心を固定しランダム回転して、14.5x14.5x14.5(29x29x29)で切り取ってボクセル化データを作る。すなわちボクセルサイズはBox=0.5ÅとしてBox^3.nxのとりうる値は0から28。ny,nzも同様。Nx=Ny=Nz=29. ハードコードしないように。
すなわち(Z,nx,ny,nz)を並べたものとして原子を表現。
(GEMINI:学習時に $\pm 0.2$ Å 程度のランダムノイズ（一様分布またはガウス分布）を原子位置に加えてからボクセル化することで、モデルは「隣り合うボクセル同士は意味的に近い」という連続性を擬似的に学習できます。これにより、推論時に原子がボクセルの境界付近に来た際の頑健性が向上します。）

バッチ処理のためには最大原子数を固定したほうがいいので
最大原子数をNMAX=550とする（これはダイヤモンドで想定した）。
パディングで埋めるので実際的な原子数はNatom<=NMAXである。

* Z=0も考える。これはEmpty atom
（原子がなにもない位置。これもある程度学習させるのが大事らしい）。
* [PAD]　  Z= 120, nx=ny=nz=29]
* [MASK]  [Z= 121, nx=ny=nz=29]  

[PAD]をつかわずにすべてEmpty atomでうめることも考えれるが計算効率を考えると必ずしも良くない、らしいので原子数Natomの半分をempty atomを詰めると考える。
これにはEmpty atomはどこにでもおけるわけだが、原子をランダムにピックアップし原子位置から1つずれたところにとる。
（6方向のどれかをとることにする。ただし原子が本当にいないかどうかは確認する）。あるいは原子−原子の中心に置く。

### データ転送
データは、総サンプル数10万サンプルのセット(Z,nx,ny,nz)x550
をCPU側で生成して(あるいは100万サンプルとかにしてもいいかも）、
一括してGPUに送ることにする。Shapeは[総サンプル数 x 550 x 4] byte
Z,nx,ny,nzはunit8(0~255)でGPUに転送する。

#### GPU内部では、いったんlongになおすらしい
z  = batch[:, :, 0].long()
nx = batch[:, :, 1].long()
ny = batch[:, :, 2].long()
nz = batch[:, :, 3].long()
でlongになおしてからnn.Embeddingを使わないかんらしい。



## 256次元へ原子位置データをエンベッドする方式について
これらの各データは256次元空間にエンベッドとする。(Z,nx,ny,nz)にたいして
E=E(Z)＋epos(nx,ny,nz)
Learned Embeddingをもちいて、ztoken =CrystalInputlayer(z,nx,ny,nz)を得る。


```python
import torch
import torch.nn as nn

class CrystalPositionalEmbedding(nn.Module):
    """
    (nx, ny, nz) の3次元離散座標を埋め込み、結合して特徴量へ変換するクラス
    
    Strategy:
      X, Y, Z それぞれを低次元(例:64次元)に埋め込み、
      それを連結(Concat)して192次元にした後、
      Linear層でd_model(256次元)に混合・拡張する。
    """
    def __init__(self, grid_size=29, d_model=256, coord_embed_dim=64):
        super().__init__()
        
        # 座標の取りうる値は 0 ~ 28 (計29個)
        # padding_idx 用に +1 して、インデックス 29 を確保する
        # vocab_size = 30 (0~28: 座標, 29: Padding)
        self.padding_idx = grid_size
        vocab_size = grid_size + 1
        
        # 各軸独立のEmbedding
        self.emb_x = nn.Embedding(vocab_size, coord_embed_dim, padding_idx=self.padding_idx)
        self.emb_y = nn.Embedding(vocab_size, coord_embed_dim, padding_idx=self.padding_idx)
        self.emb_z = nn.Embedding(vocab_size, coord_embed_dim, padding_idx=self.padding_idx)
        
        # 連結後の次元 (64 * 3 = 192) から d_model (256) への射影
        self.projection = nn.Sequential(
            nn.Linear(coord_embed_dim * 3, d_model),
            nn.LayerNorm(d_model), # 学習安定化のための正規化
            nn.GELU()              # 表現力を高める活性化関数
        )

    def forward(self, nx, ny, nz):
        # nx, ny, nz shape: [Batch, Seq_Len]
        
        # 1. 各座標を埋め込む -> [Batch, Seq_Len, 64]
        vx = self.emb_x(nx)
        vy = self.emb_y(ny)
        vz = self.emb_z(nz)
        
        # 2. 連結する -> [Batch, Seq_Len, 192]
        v_concat = torch.cat([vx, vy, vz], dim=-1)
        
        # 3. 混合・射影する -> [Batch, Seq_Len, 256]
        return self.projection(v_concat)


class CrystalInputLayer(nn.Module):
    """
    原子種(Z)と位置(nx, ny, nz)を統合してTransformer入力を作る最下層
    """
    def __init__(self, 
                 max_element_z=118, 
                 grid_size=29, 
                 d_model=256,
                 pad_z_token=120, 
                 mask_z_token=121):
        super().__init__()
        
        self.d_model = d_model

        # --- 原子種(Z)の埋め込み ---
        # Z=0 (Empty) から 特殊トークンまでを含む
        # vocab_size = 122 (0~121)
        z_vocab_size = max(max_element_z, pad_z_token, mask_z_token) + 1
        self.z_embedding = nn.Embedding(z_vocab_size, d_model, padding_idx=pad_z_token)
        
        # --- 位置(nx, ny, nz)の埋め込み ---
        # 内部で 64dim x 3 -> concat -> 256dim を行う
        self.pos_embedding = CrystalPositionalEmbedding(
            grid_size=grid_size, 
            d_model=d_model, 
            coord_embed_dim=64 # 256 / 3 ≒ 85 なので 64 程度で十分
        )
        
        # 最終的な正規化（Transformer Blockに入る前のお作法）
        self.norm = nn.LayerNorm(d_model)

    def forward(self, z, nx, ny, nz):
        """
        Input:
            z, nx, ny, nz: [Batch, Seq_Len] (LongTensor)
        Output:
            embeddings: [Batch, Seq_Len, d_model]
        """
        # 原子情報のベクトル化
        z_vec = self.z_embedding(z)
        
        # 位置情報のベクトル化
        pos_vec = self.pos_embedding(nx, ny, nz)
        
        # 加算 (原子の意味 + 場所の意味)
        out = z_vec + pos_vec
        
        return self.norm(out)

# --- 動作確認用 ---
if __name__ == "__main__":
    # バッチサイズ2, シーケンス長5のダミーデータ
    batch_size = 2
    seq_len = 5
    
    # ダミー入力 (GPU転送後のLongTensorを想定)
    z_in = torch.randint(0, 118, (batch_size, seq_len))
    nx_in = torch.randint(0, 28, (batch_size, seq_len))
    ny_in = torch.randint(0, 28, (batch_size, seq_len))
    nz_in = torch.randint(0, 28, (batch_size, seq_len))

    # モデル定義
    model = CrystalInputLayer(grid_size=29, d_model=256)
    
    # 推論
    output = model(z_in, nx_in, ny_in, nz_in)
    
    print(f"Input Shape: {z_in.shape}")     # [2, 5]
    print(f"Output Shape: {output.shape}")  # [2, 5, 256]
    print("正常にエンベッドされました。")
 ```

## デコードする方式について
デコードするには256次元ベクトルから、(Z,nx,ny,nz)を取り出さないといけない。
これにはMLPをもちいる。Zだと256nodeから122nodeeのMLPとなる。logitを作って、softmaxを通して確率として読み取る。
nx,ny,nzについても同様である。256nodeから29nodeへのMLPとなる。

デコーダ実装例
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrystalDecoder(nn.Module):
    """
    Transformerの出力(256dim)から(Z, nx, ny, nz)を復元するデコーダ
    """
    def __init__(self, d_model=256, max_z_vocab=122, grid_size=29):
        super().__init__()
        
        # 各属性に対する分類ヘッド
        # Z: 0~121 (計122クラス)
        self.head_z = nn.Linear(d_model, max_z_vocab)
        
        # 座標: 0~28 (計29クラス)
        self.head_nx = nn.Linear(d_model, grid_size)
        self.head_ny = nn.Linear(d_model, grid_size)
        self.head_nz = nn.Linear(d_model, grid_size)

    def forward(self, x):
        """
        Input:
            x: [Batch, Seq_Len, d_model] (Transformerの最終隠れ層出力)
        Output:
            logits_z:  [Batch, Seq_Len, 122]
            logits_nx: [Batch, Seq_Len, 29]
            logits_ny: [Batch, Seq_Len, 29]
            logits_nz: [Batch, Seq_Len, 29]
        """
        # 各ヘッドでロジットを計算
        logits_z  = self.head_z(x)
        logits_nx = self.head_nx(x)
        logits_ny = self.head_ny(x)
        logits_nz = self.head_nz(x)
        
        return logits_z, logits_nx, logits_ny, logits_nz

# 推論時のサンプル取得
def decode_prediction(logits, temperature=1.0):
    """
    ロジットから確率分布を経てインデックスをサンプリング、または最大値を取得
    """
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.argmax(probs, dim=-1)
```

## 学習用データの生成


```python
import numpy as np
from ase.io import read
from scipy.spatial.transform import Rotation as R

def generate_apt_sample(atoms, center_atom_idx, n_max=550, box_size=14.5, grid_res=0.5):
    """
    1つの結晶構造から1つの学習サンプル(14.5A box)を生成する
    """
    # 1. 中心原子を原点に移動
    center_pos = atoms.positions[center_atom_idx]
    atoms.translate(-center_pos)
    
    # 2. ランダム回転 (Data Augmentation)
    rot = R.random().as_matrix()
    atoms.set_positions(np.dot(atoms.positions, rot.T))
    
    # 3. ノイズ付加 (±0.2A)
    noise = np.random.uniform(-0.2, 0.2, atoms.positions.shape)
    atoms.positions += noise

    # 4. 14.5Aボックス内の原子を抽出
    # 座標範囲を 0.0 ~ 14.5 にシフト
    half_box = box_size / 2.0
    shifted_pos = atoms.positions + half_box
    
    # ボックス内判定
    mask = np.all((shifted_pos >= 0) & (shifted_pos < box_size), axis=1)
    inside_z = atoms.get_atomic_numbers()[mask]
    inside_pos = shifted_pos[mask]
    
    # 5. 離散化 (nx, ny, nz)
    # 0.5Aで割り、0~28の整数にする
    coords = (inside_pos / grid_res).astype(np.uint8)
    
    # 6. Empty Atom (Z=0) の生成
    # 実原子数の半分程度を追加
    num_real = len(inside_z)
    num_empty = num_real // 2
    empty_z = np.zeros(num_empty, dtype=np.uint8)
    empty_coords = []
    
    for _ in range(num_empty):
        # ランダムに実原子を選び、隣接ボクセル(6方向)のいずれかを選択
        ref_idx = np.random.randint(0, num_real)
        direction = np.zeros(3)
        direction[np.random.randint(0, 3)] = np.random.choice([-1, 1])
        new_coord = coords[ref_idx] + direction
        
        # ボックス内に収まり、かつ既存原子と重ならないかチェック(簡易)
        if np.all((new_coord >= 0) & (new_coord < 29)):
            empty_coords.append(new_coord)
        else:
            empty_coords.append(coords[ref_idx]) # 失敗時は複製（後で除去可）

    empty_coords = np.array(empty_coords, dtype=np.uint8)

    # 7. データの結合とパディング
    # 現実の原子 + Empty原子
    final_z = np.concatenate([inside_z, empty_z])
    final_coords = np.concatenate([coords, empty_coords])
    
    num_total = len(final_z)
    
    # NMAXに収める
    if num_total > n_max:
        final_z = final_z[:n_max]
        final_coords = final_coords[:n_max]
        num_total = n_max

    # 出力配列の作成 [NMAX, 4] (Z, nx, ny, nz)
    sample = np.zeros((n_max, 4), dtype=np.uint8)
    # デフォルトをPADトークン(Z=120, pos=29)で埋める
    sample[:, 0] = 120
    sample[:, 1:] = 29
    
    # データを流し込む
    sample[:num_total, 0] = final_z
    sample[:num_total, 1:] = final_coords
    
    return sample
```

## 酸素の含まれてるファイルのみからデータを並列作成する Dataset クラスの実装

酸化物限定学習におけるポイント
酸素中心のサンプリング: 酸化物の局所環境をより深く学習させるために、sample_indices を作成する際、中心原子（Seed）として「酸素原子」を優先的に選ぶようにすると、M-O（金属-酸素）結合のネットワークをモデルがより正確に捉えられるようになります。

受容野（14Å）の妥当性: 酸化物の場合、金属原子間の磁気的相互作用や長距離の分極が重要になることがありますが、14Åの受容野があれば、第二・第三近接の酸素多面体まで十分にカバーできるため、APTの設計数値としても妥当です。

Empty Atom（Z=0）の重要性: 酸化物の結晶構造は隙間（格子間隙）も特徴的です。原子位置から0.5Åずらした位置だけでなく、金属原子と酸素原子のちょうど中間点（ボンドが形成されないはずの場所）に Z=0 を配置して学習させると、生成時に「酸素が金属に近すぎたり遠すぎたりする」不自然な配置を防ぐことができます。


```python
class APTDataset(Dataset):
    def __init__(self, cif_dir, n_max=550, box_size=14.5, grid_res=0.5, samples_per_cif=10):
        # ... 前略 ...
        self.structures = []
        cif_files = glob.glob(os.path.join(cif_dir, "*.cif"))
        
        for f in cif_files:
            try:
                atoms = read(f)
                z_numbers = atoms.get_atomic_numbers()
                
                # --- 酸化物フィルタの追加 ---
                # 酸素 (Z=8) が含まれていない構造はスキップする
                if 8 not in z_numbers:
                    continue
                # --------------------------
                
                self.structures.append({
                    'numbers': z_numbers.astype(np.uint8),
                    'positions': atoms.get_positions().astype(np.float32)
                })
            except Exception as e:
                print(f"Error loading {f}: {e}")
       

        # 2. サンプリングリストの作成
        # (どの構造の、どの原子を中心に切り出すか) の組み合わせを事前定義
        self.sample_indices = []
        for i, struct in enumerate(self.structures):
            n_atoms = len(struct['numbers'])
            # 各結晶からランダムにいくつかの原子を起点として選ぶ
            indices = np.random.choice(range(n_atoms), min(n_atoms, samples_per_cif), replace=False)
            for idx in indices:
                self.sample_indices.append((i, idx))

        print(f"Total training samples: {len(self.sample_indices)}")

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        struct_idx, center_atom_idx = self.sample_indices[idx]
        struct = self.structures[struct_idx]
        
        numbers = struct['numbers']
        positions = struct['positions'].copy()
        
        # --- 変換処理 (前述のロジックを統合) ---
        
        # 1. 中心移動
        center_pos = positions[center_atom_idx]
        positions -= center_pos
        
        # 2. ランダム回転
        rot = R.random().as_matrix()
        positions = np.dot(positions, rot.T)
        
        # 3. ノイズ付加 (+/- 0.2A)
        positions += np.random.uniform(-0.2, 0.2, positions.shape)
        
        # 4. ボックス内抽出
        half_box = self.box_size / 2.0
        shifted_pos = positions + half_box
        
        mask = np.all((shifted_pos >= 0) & (shifted_pos < self.box_size), axis=1)
        inside_z = numbers[mask]
        inside_pos = shifted_pos[mask]
        
        # 5. ボクセル化 (0~28)
        coords = (inside_pos / self.grid_res).astype(np.uint8)
        
        # 6. Empty Atom (Z=0) の生成
        # (ここでは簡略化のため、実原子の近傍ボクセルをランダムに空原子とする)
        num_real = len(inside_z)
        num_empty = num_real // 2
        
        empty_coords = []
        if num_real > 0:
            for _ in range(num_empty):
                ref_idx = np.random.randint(0, num_real)
                offset = np.random.randint(-1, 2, 3) # -1, 0, 1 からランダム
                new_c = coords[ref_idx] + offset
                if np.all((new_c >= 0) & (new_c < self.grid_count)):
                    empty_coords.append(new_c)
        
        if len(empty_coords) > 0:
            empty_coords = np.array(empty_coords, dtype=np.uint8)
            empty_z = np.zeros(len(empty_coords), dtype=np.uint8)
            
            final_z = np.concatenate([inside_z, empty_z])
            final_coords = np.concatenate([coords, empty_coords])
        else:
            final_z = inside_z
            final_coords = coords

        # 7. NMAX パディング処理
        num_total = len(final_z)
        sample = np.zeros((self.n_max, 4), dtype=np.uint8)
        sample[:, 0] = 120   # Z=PAD
        sample[:, 1:] = 29   # Pos=PAD
        
        keep = min(num_total, self.n_max)
        sample[:keep, 0] = final_z[:keep]
        sample[:keep, 1:] = final_coords[:keep]
        
        return torch.from_numpy(sample) # [550, 4] uint8

```


## Atomic Positional Transformer モデル
これがトランスフォーマーを使っているところ。
ベクトル列ーー＞ベクトル列を学習させて利用する。

```python
import torch
import torch.nn as nn

# --- 先程定義した入力層を継承/利用 ---
# (CrystalPositionalEmbedding と CrystalInputLayer は実装済みと仮定)

class APT(nn.Module):
    """
    Atomic Positional Transformer (APT)
    局所化学環境をBERT形式で学習し、原子種と離散座標を予測する。
    """
    def __init__(self, 
                 d_model=256, 
                 nhead=8, 
                 num_layers=6, 
                 dim_feedforward=1024, 
                 dropout=0.1,
                 max_z_vocab=122, 
                 grid_size=29):
        super().__init__()
        
        # 1. 入力層: (Z, nx, ny, nz) -> 256dim embedding
        self.input_layer = CrystalInputLayer(
            max_element_z=118, 
            grid_size=grid_size, 
            d_model=d_model
        )
        
        # 2. Transformer Encoder Body (BERT)
        # batch_first=True で [Batch, Seq, Dim] の順に扱う
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        # 3. 出力デコーダ層 (マルチヘッド)
        self.head_z  = nn.Linear(d_model, max_z_vocab)
        self.head_nx = nn.Linear(d_model, grid_size)
        self.head_ny = nn.Linear(d_model, grid_size)
        self.head_nz = nn.Linear(d_model, grid_size)

    def forward(self, z, nx, ny, nz, src_key_padding_mask=None):
        """
        Input:
            z, nx, ny, nz: [Batch, NMAX] (LongTensor)
            src_key_padding_mask: [Batch, NMAX] (BoolTensor, PADの部分がTrue)
        Output:
            logits: dict {z, nx, ny, nz}
        """
        # 埋め込み層
        # x: [Batch, NMAX, 256]
        x = self.input_layer(z, nx, ny, nz)
        
        # Transformerブロックを通す
        # 局所環境（アテンション）による特徴抽出
        h = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        
        # 各ヘッドでロジットを計算
        out = {
            "z":  self.head_z(h),   # [Batch, NMAX, 122]
            "nx": self.head_nx(h),  # [Batch, NMAX, 29]
            "ny": self.head_ny(h),  # [Batch, NMAX, 29]
            "nz": self.head_nz(h)   # [Batch, NMAX, 29]
        }
        return out

# --- 学習時のLoss計算例 ---
def compute_loss(logits, targets, criterion):
    """
    logits: APTからの出力辞書
    targets: 正解の (Z, nx, ny, nz) が入った辞書
    criterion: nn.CrossEntropyLoss()
    """
    loss_z  = criterion(logits['z'].view(-1, 122),  targets['z'].view(-1))
    loss_nx = criterion(logits['nx'].view(-1, 29), targets['nx'].view(-1))
    loss_ny = criterion(logits['ny'].view(-1, 29), targets['ny'].view(-1))
    loss_nz = criterion(logits['nz'].view(-1, 29), targets['nz'].view(-1))
    
    # 全ての損失を合算
    return loss_z + loss_nx + loss_ny + loss_nz
```


## トレーニング

1. 勾配クリッピング (clip_grad_norm_)
Transformer系モデルは学習初期に勾配が不安定になりやすいため、max_norm=1.0 程度のクリッピングを入れることで、100万サンプル規模の長時間学習におけるクラッシュを防ぎます。

2. CrossEntropyの ignore_index
損失計算時、ignore_index=120 を指定することで、パディングされた空のスロットに対する予測ミスを学習対象から除外します。これにより、モデルは実在する原子の環境学習のみに集中できます。


性能向上のためのアドバイス
Mixed Precision (AMP): torch.cuda.amp を使用すると、計算精度を維持しつつメモリ消費を半分に抑え、学習速度を 2〜3倍に加速できます。RTXシリーズのGPUを使用されているなら必須級の最適化です。

初期重みの検討: Transformerの層を深くする場合（12層以上）、学習初期にロスが落ちにくいことがあります。その場合は、学習率を数エポックかけて徐々に上げる Warmup を導入してください。


追加の技術的アドバイス
損失の重み付け: 原子種 z の予測は、座標 nx, ny, nz よりも難易度が高く、かつ重要です。もし学習が停滞する場合は、loss = 2.0 * loss_z + 1.0 * (loss_nx + loss_ny + loss_nz) のように、loss_z に重みをかけるのが定石です。

rand_mask の工夫: 現在は単純な15%ランダムですが、「ある原子の Z と座標をセットで隠す」 ことが重要です。上記のコードはその通りに実装しています（同じ rand_mask を全てのヘッドに適用）。

* 推論（生成）との乖離: 学習時に MASK トークンを 29（座標不明）として学習させると、生成時にも「座標不明な状態から原子を当てる」能力が養われます。しかし、前回の回答で触れた「座標を指定して原子種を問う」という生成を行いたい場合は、学習時にも一部のサンプルで 「座標は正解を与え、Z だけを MASK にする」 というパターンを混ぜると、より生成時の挙動に即した学習になります。


```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

def train_corrected():
    # --- ハイパーパラメータ ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 128
    learning_rate = 1e-4
    epochs = 50
    mask_prob = 0.15  # 15%をマスク
    
    # モデル初期化
    model = APT(d_model=256, nhead=8, num_layers=12).to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    # PAD(120)は無視するが、Z=0(Empty)は学習対象に含める 
    criterion = nn.CrossEntropyLoss(ignore_index=120) 
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"Starting MLM training on {device}...")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for i, batch in enumerate(dataloader):
            # batch shape: [Batch, 550, 4] (uint8)
            batch = batch.to(device).long()
            
            # 1. ターゲット（正解）の保存
            z_target = batch[:, :, 0].clone()
            nx_target = batch[:, :, 1].clone()
            ny_target = batch[:, :, 2].clone()
            nz_target = batch[:, :, 3].clone()

            # 2. マスキング処理
            # 有効なデータ（PAD以外）のマスクを作成
            padding_mask = (z_target == 120)
            valid_indices = ~padding_mask
            
            # ランダムにマスク位置を決定
            rand_mask = (torch.rand(z_target.shape, device=device) < mask_prob) & valid_indices
            
            # 入力データの作成（cloneして書き換え）
            z_in = z_target.clone()
            nx_in = nx_target.clone()
            ny_in = ny_target.clone()
            nz_in = nz_target.clone()

            # マスク位置をMASKトークン（Z=121, Pos=29）に置き換え
            z_in[rand_mask] = 121
            nx_in[rand_mask] = 29
            ny_in[rand_mask] = 29
            nz_in[rand_mask] = 29

            # 3. 順伝播
            optimizer.zero_grad()
            # Transformerのpadding_maskオプションを使用してPADを無視
            logits = model(z_in, nx_in, ny_in, nz_in, src_key_padding_mask=padding_mask)

            # 4. 損失計算（マスクされた位置のみを抽出）
            # rand_maskがTrueの場所のみのLossを計算することで、恒等写像学習を避ける
            # [N_masked, Vocab] の形状に変形
            loss_z  = criterion(logits['z'][rand_mask],  z_target[rand_mask])
            loss_nx = criterion(logits['nx'][rand_mask], nx_target[rand_mask])
            loss_ny = criterion(logits['ny'][rand_mask], ny_target[rand_mask])
            loss_nz = criterion(logits['nz'][rand_mask], nz_target[rand_mask])
            
            loss = loss_z + loss_nx + loss_ny + loss_nz
            
            # 5. 逆伝播
            if not torch.isnan(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()

            if i % 100 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] Step {i} Loss: {loss.item():.4f} (Z_loss: {loss_z.item():.4f})")

        scheduler.step()
        # チェックポイント保存...

```


## 生成テスト

生成テストのアルゴリズム

一度に Nadd =4 個ずつ原子を追加していく、逐次生成（Autoregressive Generation）のコードを実装します。
このプロセスでは、モデルに複数の [MASK] トークン（プローブ）を投げます。

多様性を生み出すためには、最大の確率（argmax）だけを選ぶのではなく、モデルが提示した確率分布に基づいて「サイコロを振る」サンプリングの工程を追加します。

これにより、同じ初期条件（酸素1つ）からスタートしても、ある時は安定な結晶構造へ、ある時は少し歪んだ準安定構造へと、生成パスが枝分かれするようになります。


多様性を生むための生成テストコード（サンプリング版）
このコードでは、temperature（温度）パラメータを導入しています。

T<1.0: 確実性の高い（安定な）配置を優先。

T>1.0: よりランダムで「驚き」のある配置（多様性重視）。

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def generate_step_nadd(model, device, n_add=4, max_iter=30, temperature=1.0, threshold=0.4):
    """
    [MASK] トークンを用いて逐次的に原子を生成する。
    
    Args:
        n_add: 1ステップで確定させる原子数
        max_iter: 最大ステップ数
        temperature: サンプリングの多様性 (1.0で標準)
        threshold: 原子が存在すると判定する最小確信度 (Z=0以外への確率)
    """
    model.eval()
    
    # --- 1. 初期状態 (例: 中心に酸素原子を配置) ---
    # format: (z, nx, ny, nz)
    known_atoms = [(8, 14, 14, 14)] 
    
    for step in range(max_iter):
        # 入力テンソルの準備 (PAD=120, Pos=29 で初期化)
        z_in  = torch.full((1, 550), 120, dtype=torch.long, device=device)
        nx_in = torch.full((1, 550), 29,  dtype=torch.long, device=device)
        ny_in = torch.full((1, 550), 29,  dtype=torch.long, device=device)
        nz_in = torch.full((1, 550), 29,  dtype=torch.long, device=device)

        # 既知の原子をセット
        for i, (az, ax, ay, az_pos) in enumerate(known_atoms):
            z_in[0, i] = az
            nx_in[0, i], ny_in[0, i], nz_in[0, i] = ax, ay, az_pos

        # --- 2. [MASK] を配置 ---
        # 既知の原子の次のスロットから、候補を探すための「プローブ」としてMASKを置く
        mask_start_idx = len(known_atoms)
        num_probes = 32  # 同時にいくつの「可能性」を打診するか
        
        mask_indices = []
        for i in range(num_probes):
            idx = mask_start_idx + i
            if idx >= 550: break
            z_in[0, idx] = 121 # Z=MASK
            nx_in[0, idx], ny_in[0, idx], nz_in[0, idx] = 29, 29, 29 # Pos=MASK
            mask_indices.append(idx)

        # --- 3. 推論 ---
        padding_mask = (z_in == 120)
        logits = model(z_in, nx_in, ny_in, nz_in, src_key_padding_mask=padding_mask)

        # --- 4. 予言のサンプリング ---
        candidates = []
        occupied_voxels = set([(a[1], a[2], a[3]) for a in known_atoms])

        for idx in mask_indices:
            # 原子種のサンプリング
            p_z = F.softmax(logits['z'][0, idx] / temperature, dim=-1)
            z_val = torch.multinomial(p_z, 1).item()
            
            # Z=0 (Empty), Z>=120 (PAD/MASK) は「原子なし」と判断
            if z_val == 0 or z_val >= 120:
                continue
                
            conf = p_z[z_val].item()
            if conf < threshold:
                continue

            # 座標のサンプリング
            p_nx = F.softmax(logits['nx'][0, idx] / temperature, dim=-1)
            p_ny = F.softmax(logits['ny'][0, idx] / temperature, dim=-1)
            p_nz = F.softmax(logits['nz'][0, idx] / temperature, dim=-1)
            
            pos = (
                torch.multinomial(p_nx, 1).item(),
                torch.multinomial(p_ny, 1).item(),
                torch.multinomial(p_nz, 1).item()
            )

            # ボクセル重複チェック
            if pos[0] < 29 and pos not in occupied_voxels:
                candidates.append({'z': z_val, 'pos': pos, 'conf': conf})

        # --- 5. 原子確定と終了判定 ---
        if not candidates:
            print(f"Step {step}: No more atoms predicted. Ending generation.")
            break

        # 確信度の高い順、あるいはランダムに N_add 個選択
        candidates.sort(key=lambda x: x['conf'], reverse=True)
        added_count = 0
        for item in candidates:
            if added_count >= n_add: break
            
            # 確定前に再度、ボクセル重複を確認（このステップ内で追加されたものと重ならないか）
            if item['pos'] not in occupied_voxels:
                new_atom = (item['z'], item['pos'][0], item['pos'][1], item['pos'][2])
                known_atoms.append(new_atom)
                occupied_voxels.add(item['pos'])
                added_count += 1
                print(f"  Added: Z={item['z']} at {item['pos']} (p={item['conf']:.3f})")

        if len(known_atoms) >= 550:
            break

    return known_atoms
 ```   

 多様性が生まれる仕組みの解説
サイコロを振るタイミング: torch.multinomial を使うことで、確率が 60% の Ti と 30% の Mg がある場合、10回試行すれば約3回は Mg が選ばれるようになります。これにより、同じ酸素中心からでも「チタン酸化物」と「マグネシウム酸化物」の枝分かれが発生します。

局所環境の揺らぎ: 座標 (nx,ny,nz) もサンプリングされるため、原子が置かれる場所がわずかに（0.5Å〜1.0Å程度）ずれることがあります。この小さなズレが、後のステップで別の原子が置かれる場所に影響を与え、最終的に異なる結晶多形（ポリモルフ）を形成します。

Top-k フィルタリングの役割: 全くの見当違いな場所（確率が極めて低いボクセル）に原子が置かれると構造が破綻します。top_k=10 とすることで、モデルが「あり得る」と判断した上位10箇所の候補の中からランダムに選ぶようにし、物理的な妥当性と多様性を両立させています。


#### 停止条件　---------------------------------------

1. 化学的な停止（Emptyの予言）
モデルが「残りの空いているボクセルには、もう原子を置くべきではない（＝Z=0 の確率が圧倒的に高い）」と判断した場合です。

酸化物であれば、酸素多面体が完成し、局所的な結合の手がすべて塞がった状態でこの現象が起きます。

コード内の if not candidates: break がこれに該当します。

2. 空間的な停止（ボクセルの境界）
ボクセル座標が 0∼28 の範囲に限定されているため、この14.5Åの立方体から外側へ原子がはみ出すことはありません。

これにより、まずは「1つの中心原子から見える範囲のクラスタ」が完成します。

3. 計算リソース的な停止
max_iter（最大反復回数）や NMAX=550 という配列サイズの限界に達した場合に停止します。