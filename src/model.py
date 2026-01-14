import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import (
    GRID_SIZE,
    D_MODEL,
    COORD_EMBED_DIM,
    MAX_ELEMENT_Z,
    PAD_Z_TOKEN,
    MASK_Z_TOKEN,
    MAX_Z_VOCAB_SIZE,
    NHEAD,
    NUM_LAYERS,
    DIM_FEEDFORWARD,
    DROPOUT
)

class CrystalPositionalEmbedding(nn.Module):
    """
    (nx, ny, nz) の3次元離散座標を埋め込み、結合して特徴量へ変換するクラス
    """
    def __init__(self, grid_size=GRID_SIZE, d_model=D_MODEL, coord_embed_dim=COORD_EMBED_DIM):
        super().__init__()
        
        # 座標の取りうる値は 0 ~ 28 (計29個)
        # padding_idx 用に +1 して、インデックス 29 を確保する
        self.padding_idx = grid_size
        vocab_size = grid_size + 1
        
        # 各軸独立のEmbedding
        self.emb_x = nn.Embedding(vocab_size, coord_embed_dim, padding_idx=self.padding_idx)
        self.emb_y = nn.Embedding(vocab_size, coord_embed_dim, padding_idx=self.padding_idx)
        self.emb_z = nn.Embedding(vocab_size, coord_embed_dim, padding_idx=self.padding_idx)
        
        # 連結後の次元 (64 * 3 = 192) から d_model (256) への射影
        self.projection = nn.Sequential(
            nn.Linear(coord_embed_dim * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )

    def forward(self, nx, ny, nz):
        # nx, ny, nz shape: [Batch, Seq_Len]
        
        vx = self.emb_x(nx)
        vy = self.emb_y(ny)
        vz = self.emb_z(nz)
        
        v_concat = torch.cat([vx, vy, vz], dim=-1)
        
        return self.projection(v_concat)


class CrystalInputLayer(nn.Module):
    """
    原子種(Z)と位置(nx, ny, nz)を統合してTransformer入力を作る最下層
    """
    def __init__(self, 
                 max_z_vocab=MAX_Z_VOCAB_SIZE,
                 grid_size=GRID_SIZE, 
                 d_model=D_MODEL,
                 pad_z_token=PAD_Z_TOKEN,
                 coord_embed_dim=COORD_EMBED_DIM):
        super().__init__()
        
        self.d_model = d_model

        # --- 原子種(Z)の埋め込み ---
        self.z_embedding = nn.Embedding(max_z_vocab, d_model, padding_idx=pad_z_token)
        
        # --- 位置(nx, ny, nz)の埋め込み ---
        self.pos_embedding = CrystalPositionalEmbedding(
            grid_size=grid_size, 
            d_model=d_model, 
            coord_embed_dim=coord_embed_dim
        )
        
        self.norm = nn.LayerNorm(d_model)

    def forward(self, z, nx, ny, nz):
        # 原子情報のベクトル化
        z_vec = self.z_embedding(z)
        
        # 位置情報のベクトル化
        pos_vec = self.pos_embedding(nx, ny, nz)
        
        # 加算
        out = z_vec + pos_vec
        
        return self.norm(out)


class CrystalDecoder(nn.Module):
    """
    Transformerの出力(256dim)から(Z, nx, ny, nz)を復元するデコーダ
    (APTクラス内に統合実装することも可能だが、再利用性のために分離も可。
     ただしAPT.mdの実装ではAPTクラス内にheadを持つ形になっているため、
     ここではAPTクラス内で定義しつつ、外出しも可能なようにしておく)
    """
    pass # 今はAPTクラスに直接実装する形をとる


class APT(nn.Module):
    """
    Atomic Positional Transformer (APT)
    """
    def __init__(self, 
                 d_model=D_MODEL, 
                 nhead=NHEAD, 
                 num_layers=NUM_LAYERS, 
                 dim_feedforward=DIM_FEEDFORWARD, 
                 dropout=DROPOUT,
                 max_z_vocab=MAX_Z_VOCAB_SIZE, 
                 grid_size=GRID_SIZE):
        super().__init__()
        
        self.input_layer = CrystalInputLayer(
            max_z_vocab=max_z_vocab,
            grid_size=grid_size, 
            d_model=d_model
        )
        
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
        
        # 出力デコーダ層
        self.head_z  = nn.Linear(d_model, max_z_vocab)
        self.head_nx = nn.Linear(d_model, grid_size)
        self.head_ny = nn.Linear(d_model, grid_size)
        self.head_nz = nn.Linear(d_model, grid_size)

    def forward(self, z, nx, ny, nz, src_key_padding_mask=None):
        x = self.input_layer(z, nx, ny, nz)
        h = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        
        out = {
            "z":  self.head_z(h),
            "nx": self.head_nx(h),
            "ny": self.head_ny(h),
            "nz": self.head_nz(h)
        }
        return out


@torch.no_grad()
def generate_step_nadd(model, device, n_add=4, max_iter=30, temperature=1.0, threshold=0.1):
    """
    [MASK] トークンを用いて逐次的に原子を生成する。
    """
    model.eval()
    
    # 1. 初期状態 (例: 中心に酸素原子を配置)
    known_atoms = [(8, 14, 14, 14)] 
    
    # N_MAX=550 は config から取るべきだが、引数やconfig参照で対応
    from src.config import N_MAX, PAD_Z_TOKEN, MASK_Z_TOKEN, BOX_SIZE # 遅延インポート
    
    for step in range(max_iter):
        # 入力テンソルの準備
        z_in  = torch.full((1, N_MAX), PAD_Z_TOKEN, dtype=torch.long, device=device)
        nx_in = torch.full((1, N_MAX), GRID_SIZE,  dtype=torch.long, device=device) # Pos=29 is padding
        ny_in = torch.full((1, N_MAX), GRID_SIZE,  dtype=torch.long, device=device)
        nz_in = torch.full((1, N_MAX), GRID_SIZE,  dtype=torch.long, device=device)

        # 既知の原子をセット
        for i, (az, ax, ay, az_pos) in enumerate(known_atoms):
            z_in[0, i] = az
            nx_in[0, i], ny_in[0, i], nz_in[0, i] = ax, ay, az_pos

        # 2. [MASK] を配置
        mask_start_idx = len(known_atoms)
        num_probes = 32
        
        mask_indices = []
        for i in range(num_probes):
            idx = mask_start_idx + i
            if idx >= N_MAX: break
            z_in[0, idx] = MASK_Z_TOKEN
            nx_in[0, idx], ny_in[0, idx], nz_in[0, idx] = GRID_SIZE, GRID_SIZE, GRID_SIZE # Pos=29 for mask too? APT.md says Pos=29
            mask_indices.append(idx)

        # 3. 推論
        # PAD部分へのマスク
        padding_mask = (z_in == PAD_Z_TOKEN)
        logits = model(z_in, nx_in, ny_in, nz_in, src_key_padding_mask=padding_mask)

        # 4. 予言のサンプリング
        candidates = []
        occupied_voxels = set([(a[1], a[2], a[3]) for a in known_atoms])

        for idx in mask_indices:
            # 原子種のサンプリング
            p_z = F.softmax(logits['z'][0, idx] / temperature, dim=-1)
            z_val = torch.multinomial(p_z, 1).item()
            
            # Z=0 (Empty), Z>=PAD_Z_TOKEN は「原子なし」と判断
            if z_val == 0 or z_val >= PAD_Z_TOKEN:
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
            if pos[0] < GRID_SIZE and pos not in occupied_voxels:
                candidates.append({'z': z_val, 'pos': pos, 'conf': conf})

        # 5. 原子確定と終了判定
        if not candidates:
            print(f"Step {step}: No more atoms predicted. Ending generation.")
            break

        candidates.sort(key=lambda x: x['conf'], reverse=True)
        added_count = 0
        for item in candidates:
            if added_count >= n_add: break
            
            if item['pos'] not in occupied_voxels:
                new_atom = (item['z'], item['pos'][0], item['pos'][1], item['pos'][2])
                known_atoms.append(new_atom)
                occupied_voxels.add(item['pos'])
                added_count += 1
                print(f"  Added: Z={item['z']} at {item['pos']} (p={item['conf']:.3f})")

        if len(known_atoms) >= N_MAX:
            break

    return known_atoms
