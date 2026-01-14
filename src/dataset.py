import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from ase.io import read
from scipy.spatial.transform import Rotation as R
from src.config import (
    N_MAX,
    BOX_SIZE,
    GRID_RES,
    GRID_SIZE,
    PAD_Z_TOKEN,
    MASK_Z_TOKEN
)

def generate_apt_sample(atoms, center_atom_idx, n_max=N_MAX, box_size=BOX_SIZE, grid_res=GRID_RES):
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
        if num_real > 0:
            ref_idx = np.random.randint(0, num_real)
            direction = np.zeros(3)
            # -1, 1 random choice for one axis
            axis = np.random.randint(0, 3)
            val = np.random.choice([-1, 1])
            direction[axis] = val
            
            new_coord = coords[ref_idx] + direction
            
            # ボックス内に収まり、かつ既存原子と重ならないかチェック(簡易)
            # 厳密な重なりチェックはコストが高いので、ここでは範囲チェックのみを行い、
            # 偶然重なった場合は許容するか、あるいは後段でクリーニングするが、
            # APT.mdにあるロジックに従い、範囲内なら追加する方針とする。
            # ただしAPT.mdのコードでは fail時に coords[ref_idx] を入れてしまっているが、
            # これはEmpty Atomが実原子と同じ位置に来る可能性があり、よろしくないかもしれない。
            # ここでは範囲内のみ追加するように修正・調整した方が安全だが、
            # 原文のロジックを尊重しつつ、範囲外なら追加しない実装にする。
            
            if np.all((new_coord >= 0) & (new_coord < GRID_SIZE)):
                empty_coords.append(new_coord)
            else:
                 # 範囲外なら追加しない、または別の場所を探す。
                 # ここではスキップする。
                 pass
        else:
            pass

    if len(empty_coords) > 0:
        empty_coords = np.array(empty_coords, dtype=np.uint8)
        # Empty coords might decrease if loaded from logic above due to skip
        # Need to adjust empty_z length
        empty_z = np.zeros(len(empty_coords), dtype=np.uint8)
        
        # 7. データの結合
        final_z = np.concatenate([inside_z, empty_z])
        final_coords = np.concatenate([coords, empty_coords])
    else:
        final_z = inside_z
        final_coords = coords

    num_total = len(final_z)
    
    # NMAXに収める
    if num_total > n_max:
        final_z = final_z[:n_max]
        final_coords = final_coords[:n_max]
        num_total = n_max

    # 出力配列の作成 [NMAX, 4] (Z, nx, ny, nz)
    sample = np.zeros((n_max, 4), dtype=np.uint8)
    # デフォルトをPADトークン(Z=120, pos=29)で埋める
    sample[:, 0] = PAD_Z_TOKEN
    sample[:, 1:] = GRID_SIZE # 29
    
    # データを流し込む
    sample[:num_total, 0] = final_z
    sample[:num_total, 1:] = final_coords
    
    return sample


class APTDataset(Dataset):
    def __init__(self, cif_dir, n_max=N_MAX, box_size=BOX_SIZE, grid_res=GRID_RES, samples_per_cif=10):
        self.n_max = n_max
        self.box_size = box_size
        self.grid_res = grid_res
        self.grid_count = GRID_SIZE # 29

        self.structures = []
        cif_files = glob.glob(os.path.join(cif_dir, "*.cif"))
        
        print(f"Loading {len(cif_files)} CIF files from {cif_dir}...")
        
        for f in cif_files:
            try:
                atoms = read(f)
                z_numbers = atoms.get_atomic_numbers()
                
                # --- 酸化物フィルタ (一時無効化) ---
                # ZnSなど酸素を含まないデータも使うため、フィルタを緩和する
                # if 8 not in z_numbers:
                #     continue
                # --------------------------
                
                self.structures.append({
                    'numbers': z_numbers.astype(np.uint8),
                    'positions': atoms.get_positions().astype(np.float32)
                })
            except Exception as e:
                print(f"Error loading {f}: {e}")
       
        print(f"Loaded {len(self.structures)} valid structures.")

        # 2. サンプリングリストの作成
        self.sample_indices = []
        for i, struct in enumerate(self.structures):
            n_atoms = len(struct['numbers'])
            # 各結晶からランダムにいくつかの原子を起点として選ぶ
            # samples_per_cif が原子数より多い場合は全原子を使う制御
            count = min(n_atoms, samples_per_cif)
            if count > 0:
                indices = np.random.choice(range(n_atoms), count, replace=False)
                for idx in indices:
                    self.sample_indices.append((i, idx))

        print(f"Total training samples: {len(self.sample_indices)}")

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        struct_idx, center_atom_idx = self.sample_indices[idx]
        struct = self.structures[struct_idx]
        
        # 構造データを復元（軽量化のためオンデマンドでAtomオブジェクト化せずnumpyで処理）
        # generate_apt_sample 関数は ase.Atoms を期待しているため、
        # ここでは Dataset クラス内で直接 numpy 計算するか、
        # あるいは ase.Atoms を再構築して generate_apt_sample を呼ぶか。
        # 効率を考えると generate_apt_sample のロジックをここ（__getitem__）に展開するか、
        # 軽量なヘルパーを使うのが良い。
        
        # APT.md の実装では __getitem__ 内にロジックが書かれていたので、それに倣う。
        
        numbers = struct['numbers']
        positions = struct['positions'].copy()
        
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
        sample[:, 0] = PAD_Z_TOKEN
        sample[:, 1:] = GRID_SIZE   # Pos=29
        
        keep = min(num_total, self.n_max)
        sample[:keep, 0] = final_z[:keep]
        sample[:keep, 1:] = final_coords[:keep]
        
        return torch.from_numpy(sample) # [NMAX, 4] uint8
