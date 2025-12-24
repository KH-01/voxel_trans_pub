# ROADMAP — APT Generation (Go-Style) Alignment

目的：**囲碁方式（候補点列挙 → 盤面評価 → 確定）**に生成過程を寄せ、再現性と物理妥当性を担保しながら、学習済みモデルで「動く」生成実験系を完成させる。  
前提：**申請整合（P0〜P3相当）は完了**。可視化（P4）は現状実行環境制約により後回し。

---

## 0. 現状（As-Is）

### 0.1 できていること
- manifest正本の仕様整合は完了
  - `N=29, nmax=550, PAD_Z=120, MASK_Z=121, EMPTY_Z=0, coord_mask_value=29`
- `viz_apt_sample_plotly.py` は **HTML出力は可能**

### 0.2 詰まり（ブロッカー）
- `generate_apt.py` 実行で **ckpt互換性（state_dict key不一致）** が発生し、生成の入口が詰まっている
- 生成アルゴリズムが「モデルが座標も吐く」前提に寄っており、囲碁方式の核（frontier列挙＋盤面評価）が未実装

### 0.3 環境制約
- サーバ環境で PNG 出力は不可（Chrome/Kaleido要件）
  - 対応方針：**サーバでHTMLのみ生成 → ローカルでPNG化**（P4-backlog）

---

## 1. ゴール（To-Be）

- 生成過程が **候補点(frontier)を盤面側で列挙**し、モデルは **候補点の評価（p(z|pos, context))** を担う
- スロット列順序の揺らぎを排除（canonicalize）
- Empty を停止判定に活用（終局の定義が明確）
- 制約は「後段フィルタ」ではなく「前段で候補を絞る」方式に
- `n_add>1` の同時確定は、逐次採択＋盤面更新で競合を抑制
- 出力が物理処理（ase.Atoms 等）へ接続できる形に整備
- seed固定で再現可能、seed変更で枝分かれを観測できる

---

## 2. フェーズG：生成実験系の正本化（最優先）

### G0：生成仕様の“正本”を確立
**狙い：生成手順・停止条件・並べ替え規約を固定し、改修後も比較可能にする。**

- [G0-1] `docs/generation_spec.md` 作成（生成正本）
  - 受容野：`14.5Å`（`N=29`, `voxel=0.5Å`）
  - seed token：`Z,nx,ny,nz`（例：`8,14,14,14`）
  - frontier定義（G2で実装）
  - canonicalize規約（G3で実装）
  - 停止条件（Empty優勢／frontier枯渇／steps上限／nmax上限）
  - 出力形式（tokens.npy / tokens.json / xyz 等：G8で整備）

**成果物**
- `docs/generation_spec.md`

---

### G1：モデルロード互換性を解決（入口を通す）
**狙い：ckptロードとforward API差を吸収し、生成実験の実行可能性を確保。**

- [G1-1] state_dict key 正規化（wrapper/変換マップ）
  - `input_layer.*` 系と `z_emb/pos_emb.*` 系の差を吸収
  - strict=Falseで読みつつ、missing/unexpected を最小化
- [G1-2] forward API を統一する `forward_logits()` を正本化
  - `model(z,nx,ny,nz, src_key_padding_mask=...)` 型
  - `model(batch_tokens)` 型
  - を吸収して logits を返す

**成果物**
- `scripts/generation/generate_apt.py`（互換対応版）
- `tests/test_ckpt_compat.py`（ckptロードが通ることだけを検証）

---

## 3. 生成過程の設計寄せ（差分①〜⑧を工程化）

### G2：差分① 候補点（frontier）生成を実装
**狙い：「候補点列挙→評価→確定」の核を作る。**

- [G2-1] frontier生成（最小版）
  - 既知原子の6近傍（±1,0,0 等）を候補化
  - ボックス内（0..N-1）チェック
  - 既占有ボクセル除外
- [G2-2] frontier拡張（任意）
  - 2-hop（距離2）まで
  - 局所空隙探索（既知原子AABB + margin 内の空点追加）

**成果物**
- `src/mivox/generation/frontier.py`
- `scripts/generation/generate_apt.py` 統合（候補点生成をモデル外部へ）

---

### G3：差分② スロット列の順序不変性（Permutation）対策
**狙い：append順依存を排除して、安定性・再現性を上げる。**

- [G3-1] canonical order 実装
  - 例：`(nx,ny,nz)` 辞書順 → 同一座標で `Z` 順
  - 代替：中心から距離順→辞書順
- [G3-2] 生成ループで常に canonicalize
  - 追加ごとに tokens を並べ替え
  - PAD/MASK 挿入位置も安定化

**成果物**
- `src/mivox/generation/canonicalize.py`
- `docs/generation_spec.md` に規約明記

---

### G4：差分③ Empty の意味付けを生成へ導入
**狙い：Empty を停止判定・盤面状態として活かす。**

- [G4-1] 出力としての Empty（停止判定の正本化）
  - 候補点 pos ごとに `p(z=EMPTY | pos, context)` を評価
  - 終局定義（例）：上位K候補で `max_p_nonempty < threshold` かつ empty優勢
- [G4-2] 入力としての Empty（任意）
  - frontier点に “Empty token を置いた盤面” も評価対象に含める検討

**成果物**
- `src/mivox/generation/stop_criteria.py`
- `scripts/generation/generate_apt.py` 統合（停止判定）

---

### G5：差分④ スコア（確信度）を盤面評価へ寄せる
**狙い：conf を p(z)単体ではなく「候補点posごとの評価」にする。**

- [G5-1] 条件付き評価（最小版）
  - pos を固定し、モデル入力側で「このposを評価するプローブ」を作る
  - `score(pos) = max_{z≠empty,pad,mask} p(z | pos, context)`
- [G5-2] joint/複合スコア（任意）
  - `log p(z)+log p(nx)+log p(ny)+log p(nz)` 等（座標を吐かせる場合）

**成果物**
- `src/mivox/generation/scoring.py`
- 生成ログへ `top_candidates` を保存（検証用）

---

### G6：差分⑤ 物理・幾何制約を「前段フィルタ」に移動
**狙い：候補点列挙 → 制約で削る → モデル評価 の順で破綻を減らす。**

- [G6-1] min-voxel-dist を frontierフィルタに適用
- [G6-2] Å換算距離（voxel_size反映）の簡易制約
- [G6-3] 元素依存距離制約（任意）
  - 共価半径/イオン半径テーブルで粗く導入

**成果物**
- `src/mivox/generation/constraints.py`
- `docs/generation_spec.md` に適用順序を明記

---

### G7：差分⑥ n_add 同時確定の競合処理
**狙い：同一ステップ内の近傍競合を防ぎ、「打つ→盤面更新」を反映。**

- [G7-1] greedy逐次採択
  - candidatesをscore順に
  - 1つ採択するたびに occupied更新・近傍候補除外
- [G7-2] diversification（任意）
  - top-kから確率サンプリングしつつ、採択後に盤面更新

**成果物**
- `src/mivox/generation/select.py`
- `scripts/generation/generate_apt.py` 統合

---

### G8：差分⑦ 生成結果の後処理（結晶化への接続）
**狙い：tokens→物理処理へ渡せる形式へ整形。**

- [G8-1] voxel→Å座標復元（box中心基準、0.5Å換算）
- [G8-2] ase.Atoms 化（当面は cluster）
- [G8-3] 簡易クリーンアップ
  - 重複除去
  - 近接衝突除外（制約漏れの最終防波堤）

**成果物**
- `scripts/tokens_to_atoms.py`
- `artifacts/gen/*.xyz`

---

### G9：差分⑧ 再現性（seed）と確率分岐の実験設計
**狙い：同じseedで同一出力、seed変更で枝分かれ観測。**

- [G9-1] seed固定関数（random/numpy/torch/cuda）
- [G9-2] 実験プロトコル固定
  - baseline：seed=0
  - diversity：seed=0..9
  - sweep：temperature, top-k のスイープ

**成果物**
- `scripts/run_generation_sweep.sh`
- `artifacts/gen/sweep/`
- `metrics_generation.jsonl`

---

## 4. フェーズGX：生成過程の修正“作業工程”を工程表に内包（必須）

### GX-1：差分単位の改修ループ（①〜⑧の各導入ごとに実施）
1. 設計→実装の紐付け更新：`docs/generation_spec.md` を更新（正本更新）
2. 最小テスト追加：`tests/test_generation_step.py` にケース追加
   - frontier数、canonicalize安定、stop判定 等
3. 生成ログ保存：`artifacts/gen/debug_stepXX.json`
   - frontier数、採択候補、score、empty率、追加数
4. ベースライン比較：改修前後で差分が説明可能かを確認

**成果物**
- `docs/generation_spec.md`
- `tests/*`
- `artifacts/gen/debug_*`

### GX-2：最低限KPI（改修ごとに確認）
- 破綻率：衝突（距離違反）／暴走（nmax到達）／停止しない
- 安定性：seed固定で同一出力になる割合
- 多様性：seed変更で組成・配置が変わる割合

---

## 5. P4（可視化）は後回し（Backlogとして保持）
- [P4-backlog] サーバでHTML生成 → ローカルでPNG化
  - サーバ：`artifacts/fig/html/*.html`
  - ローカル：Chrome環境でスクショ／画像化（手段は運用で決定）

---

## 6. 次の工程（最短ルート）
現状のブロッカーは ckpt互換性。

1. **G1（モデルロード互換）完了**
2. **G2（frontier生成）→G3（canonicalize）** を導入して囲碁方式の核へ移行
3. G4〜G7で停止・スコア・制約・競合処理を順に強化
4. G8で物理処理への接続
5. G9で再現性・分岐の実験運用を固定

---
