from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Any, List

import numpy as np

try:
    from ase import Atoms
    from ase.io import read as ase_read
except Exception as e:
    raise ImportError(
        "ASE が必要です。requirements / 環境に ase を導入してください。"
    ) from e


@dataclass(frozen=True)
class APTTokenizerConfig:
    box_length: float = 14.5        # L [Å]
    voxel_size: float = 0.5         # Box [Å]
    nmax: int = 550                 # 固定長
    empty_ratio: float = 0.5        # Nempty ≈ Nreal * empty_ratio
    rotation: str = "discrete"      # "discrete" | "random"
    jitter_std: float = 0.0         # 0で無効
    # 衝突ルール: "closest_to_center" のみ実装（仕様のデフォルト）
    collision_rule: str = "closest_to_center"

    # 特殊トークン（固定）
    pad_z: int = 120
    mask_z: int = 121

    # Empty atom
    empty_z: int = 0


class APTTokenizer:
    """
    CIF(ASE Atoms) -> APT token sequence: [NMAX, 4] uint8
    token = (Z, nx, ny, nz)

    仕様要点:
      - N = int(round(L / Box))（ハードコード禁止）
      - 実座標インデックス nx,ny,nz ∈ {0..N-1}
      - [PAD] = (Z=120, nx=ny=nz=N)
      - [MASK] = (Z=121, nx=ny=nz=N)
      - Empty atom: Z=0
      - 中心原子固定 -> 回転 -> (任意)ジッター -> PBC対策(スーパーセル) -> クロップ -> 格子化
      - 同一格子衝突: 中心(原点)に近い原子を優先して1つ残す
      - Empty追加: 実原子から6近傍にずらす（未占有・範囲内のみ）
      - 長さ調整: >NMAX は中心距離優先で間引き、<NMAX はPADで埋める
    """

    def __init__(self, cfg: APTTokenizerConfig):
        self.cfg = cfg
        self.N = int(round(cfg.box_length / cfg.voxel_size))
        # 仕様に沿い、導出でNを決める（N=29 等の直書き禁止）
        if self.N <= 0:
            raise ValueError(f"Invalid N computed: N={self.N} from L={cfg.box_length}, Box={cfg.voxel_size}")

        # PAD/MASK の座標は N（実座標は最大N-1）
        self.PAD_TOKEN = (cfg.pad_z, self.N, self.N, self.N)
        self.MASK_TOKEN = (cfg.mask_z, self.N, self.N, self.N)

        # 量子化境界
        self.half = cfg.box_length / 2.0

    def tokenize_cif(
        self,
        cif_path: str,
        center_index: int,
        seed: int,
        rotation_param: Optional[float | int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        rotation_param:
          - rotation="discrete": int {0,1,2,3}  (0/90/180/270)
          - rotation="random": float angle [rad) (z軸回り連続)
        """
        rng = np.random.default_rng(int(seed))
        try:
            atoms = ase_read(cif_path)
        except Exception as e:
            raise RuntimeError(f"CIF読み込み失敗: {cif_path}") from e

        return self.tokenize_atoms(atoms, center_index=center_index, rng=rng, rotation_param=rotation_param)

    def tokenize_atoms(
        self,
        atoms: "Atoms",
        center_index: int,
        rng: np.random.Generator,
        rotation_param: Optional[float | int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        cfg = self.cfg

        if len(atoms) == 0:
            # 空構造は全PAD
            arr = self._pad_only()
            stats = {"n_real": 0, "n_empty": 0, "collisions": 0, "note": "empty_atoms"}
            return arr, stats

        if not (0 <= center_index < len(atoms)):
            raise IndexError(f"center_index out of range: {center_index} for natoms={len(atoms)}")

        # --- 1) 中心原子を原点へ平行移動 ---
        atoms = atoms.copy()
        center_pos = atoms.positions[center_index].copy()
        atoms.translate(-center_pos)

        # --- 2) PBC対策: クロップ欠け防止のため必要に応じてスーパーセル化 ---
        repeats = (1, 1, 1)
        if getattr(atoms, "pbc", None) is not None and np.any(atoms.pbc):
            atoms, repeats = self._maybe_make_supercell(atoms)

        # --- 3) 回転（デフォルト: 離散 0/90/180/270 z軸回り） ---
        R = self._rotation_matrix_z(rng=rng, rotation_param=rotation_param)
        pos = atoms.positions @ R.T

        # --- 4) (オプション) ジッター ---
        if cfg.jitter_std and cfg.jitter_std > 0:
            pos = pos + rng.normal(0.0, cfg.jitter_std, size=pos.shape)

        numbers = atoms.get_atomic_numbers().astype(np.int32)

        # --- 5) クロップ: 原点中心 [-L/2, L/2) ---
        in_mask = np.all((pos >= -self.half) & (pos < self.half), axis=1)
        pos = pos[in_mask]
        numbers = numbers[in_mask]

        # クロップ後ゼロの場合
        if len(numbers) == 0:
            arr = self._pad_only()
            stats = {"n_real": 0, "n_empty": 0, "collisions": 0, "repeats": repeats, "crop_kept": 0}
            return arr, stats

        # --- 6) 格子化: nx=floor((x+L/2)/Box) ---
        coords_f = (pos + self.half) / cfg.voxel_size
        coords = np.floor(coords_f).astype(np.int32)

        # 範囲外除外（安全側）
        in_grid = np.all((coords >= 0) & (coords < self.N), axis=1)
        coords = coords[in_grid]
        numbers = numbers[in_grid]
        pos = pos[in_grid]

        # --- 7) 同一格子衝突: 中心に近い原子を優先 ---
        collisions = 0
        voxel_best: Dict[Tuple[int, int, int], Tuple[float, int]] = {}
        voxel_posbest: Dict[Tuple[int, int, int], np.ndarray] = {}

        for i in range(len(numbers)):
            key = (int(coords[i, 0]), int(coords[i, 1]), int(coords[i, 2]))
            dist2 = float(pos[i, 0] ** 2 + pos[i, 1] ** 2 + pos[i, 2] ** 2)
            z = int(numbers[i])

            if key not in voxel_best:
                voxel_best[key] = (dist2, z)
                voxel_posbest[key] = pos[i]
            else:
                collisions += 1
                prev_dist2, prev_z = voxel_best[key]
                # デフォルトルール: 原点に近い方を残す
                if dist2 < prev_dist2:
                    voxel_best[key] = (dist2, z)
                    voxel_posbest[key] = pos[i]
                # tieは既存維持（決定性維持）

        real_tokens: List[Tuple[int, int, int, int]] = []
        real_dist2: List[float] = []
        occ = set()

        for (nx, ny, nz), (dist2, z) in voxel_best.items():
            real_tokens.append((z, nx, ny, nz))
            real_dist2.append(dist2)
            occ.add((nx, ny, nz))

        n_real = len(real_tokens)

        # --- 8) Empty atom 追加 ---
        target_empty = int(round(n_real * float(cfg.empty_ratio))) if n_real > 0 else 0
        empty_tokens: List[Tuple[int, int, int, int]] = []

        # 6近傍
        neighbors = np.array([
            [1, 0, 0], [-1, 0, 0],
            [0, 1, 0], [0, -1, 0],
            [0, 0, 1], [0, 0, -1],
        ], dtype=np.int32)

        attempts = 0
        max_attempts = max(50, target_empty * 20)

        while len(empty_tokens) < target_empty and attempts < max_attempts and n_real > 0:
            attempts += 1
            ref_i = int(rng.integers(0, n_real))
            ref = np.array(real_tokens[ref_i][1:], dtype=np.int32)  # (nx,ny,nz)
            d = neighbors[int(rng.integers(0, 6))]
            cand = ref + d
            cx, cy, cz = int(cand[0]), int(cand[1]), int(cand[2])
            if not (0 <= cx < self.N and 0 <= cy < self.N and 0 <= cz < self.N):
                continue
            if (cx, cy, cz) in occ:
                continue
            occ.add((cx, cy, cz))
            empty_tokens.append((cfg.empty_z, cx, cy, cz))

        n_empty = len(empty_tokens)

        # --- 9) NMAXへ整形（中心距離優先） ---
        # dist: 実原子は実座標 dist2 を採用、Emptyはボクセル中心で近似
        tokens_all: List[Tuple[int, int, int, int]] = []
        d2_all: List[float] = []

        tokens_all.extend(real_tokens)
        d2_all.extend(real_dist2)

        if n_empty > 0:
            # ボクセル中心座標で距離算出
            for (z, nx, ny, nz) in empty_tokens:
                cx = (nx + 0.5) * cfg.voxel_size - self.half
                cy = (ny + 0.5) * cfg.voxel_size - self.half
                cz = (nz + 0.5) * cfg.voxel_size - self.half
                d2_all.append(float(cx * cx + cy * cy + cz * cz))
                tokens_all.append((z, nx, ny, nz))

        # >NMAX: dist昇順で間引き（決定性のため、同距離は元順）
        if len(tokens_all) > cfg.nmax:
            idx = np.arange(len(tokens_all))
            # 安定ソート: (dist2, idx) で決定性
            order = np.lexsort((idx, np.array(d2_all, dtype=np.float64)))
            keep = order[: cfg.nmax]
            tokens_all = [tokens_all[i] for i in keep]
        # <NMAX: PADで埋める（後でまとめて）

        out = self._pad_only()
        n_keep = min(len(tokens_all), cfg.nmax)
        for i in range(n_keep):
            z, nx, ny, nz = tokens_all[i]
            out[i, 0] = np.uint8(z)
            out[i, 1] = np.uint8(nx)
            out[i, 2] = np.uint8(ny)
            out[i, 3] = np.uint8(nz)

        stats: Dict[str, Any] = {
            "n_real": int(n_real),
            "n_empty": int(n_empty),
            "collisions": int(collisions),
            "repeats": repeats,
            "crop_kept": int(len(numbers)),
        }
        return out, stats

    def _pad_only(self) -> np.ndarray:
        cfg = self.cfg
        out = np.empty((cfg.nmax, 4), dtype=np.uint8)
        out[:, 0] = np.uint8(cfg.pad_z)
        out[:, 1] = np.uint8(self.N)
        out[:, 2] = np.uint8(self.N)
        out[:, 3] = np.uint8(self.N)
        return out

    def _rotation_matrix_z(
        self,
        rng: np.random.Generator,
        rotation_param: Optional[float | int],
    ) -> np.ndarray:
        cfg = self.cfg
        if cfg.rotation == "discrete":
            if rotation_param is None:
                k = int(rng.integers(0, 4))
            else:
                k = int(rotation_param)
            angle = (np.pi / 2.0) * (k % 4)
        elif cfg.rotation == "random":
            # 仕様: 連続回転も選べる設計（z軸回り連続を採用）
            if rotation_param is None:
                angle = float(rng.random() * 2.0 * np.pi)
            else:
                angle = float(rotation_param)
        else:
            raise ValueError(f"Unknown rotation mode: {cfg.rotation}")

        c = float(np.cos(angle))
        s = float(np.sin(angle))
        R = np.array(
            [
                [c, -s, 0.0],
                [s,  c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return R

    def _maybe_make_supercell(self, atoms: "Atoms") -> Tuple["Atoms", Tuple[int, int, int]]:
        """
        PBC対策:
          クロップが欠けないよう、必要に応じてスーパーセル化してから空間抽出する。

        注意:
          C2DB由来DBのセル定義/真空層の扱いはケース依存のため、ここは保守的に実装。
          - 要確認: セルが極端に小さい/歪んだ場合、repeatが大きくなり得る。
        """
        L = float(self.cfg.box_length)

        cell = atoms.get_cell()
        vecs = np.array(cell.array, dtype=np.float64)  # (3,3)
        norms = np.linalg.norm(vecs, axis=1)           # 各格子ベクトル長

        # pbc=Falseの軸はrepeat=1に固定
        pbc = np.array(atoms.pbc, dtype=bool)

        repeats = []
        for i in range(3):
            if not pbc[i]:
                repeats.append(1)
                continue
            li = float(norms[i]) if norms[i] > 1e-8 else 0.0
            if li <= 1e-8:
                repeats.append(1)
                continue
            # L を十分覆う + 余裕2（中心周りを含める意図）
            r = int(np.ceil(L / li)) + 2
            repeats.append(max(1, r))

        rx, ry, rz = repeats[0], repeats[1], repeats[2]

        # repeatが過大になるリスクのガード（破局回避）
        # ※本当はデータ側のセル品質確認が望ましい（要確認）
        cap = 9
        rx = min(rx, cap)
        ry = min(ry, cap)
        rz = min(rz, cap)

        if (rx, ry, rz) == (1, 1, 1):
            return atoms, (1, 1, 1)

        sup = atoms.repeat((rx, ry, rz))
        return sup, (rx, ry, rz)
