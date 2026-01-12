from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence


@dataclass(frozen=True)
class EmptyDominantStopper:
    """
    G4-1: Empty を用いた停止判定（正本）

    生成ループで評価した候補点群（candidate_infos）から、top-K を見て
    - empty が十分高い候補が存在し
    - かつ non-empty の最大確信が十分低い
    場合に終局とする。

    判定は warmup（min_steps_before_stop）後のみ有効。

    candidate_info 必須キー:
      - best_p: float  (best non-empty probability at this pos)
      - p_empty: float (probability of EMPTY at this pos)
      - pos: [x,y,z]   (optional: used only for debug)
    """

    empty_stop_threshold: float = 0.95
    min_nonempty_prob: float = 0.02
    min_steps_before_stop: int = 10
    topk: int = 10

    def should_stop(self, step: int, candidate_infos: Sequence[Dict[str, Any]]) -> tuple[bool, Dict[str, Any]]:
        metrics = summarize_candidates(candidate_infos, topk=self.topk)
        metrics["rule"] = "empty_dominant_topk"
        metrics["step"] = int(step)
        metrics["min_steps_before_stop"] = int(self.min_steps_before_stop)
        metrics["empty_stop_threshold"] = float(self.empty_stop_threshold)
        metrics["min_nonempty_prob"] = float(self.min_nonempty_prob)
        metrics["topk"] = int(self.topk)

        if step < self.min_steps_before_stop:
            metrics["warmup_active"] = True
            return False, metrics

        metrics["warmup_active"] = False

        # G4-1: top-K 内で empty が高い候補がある && non-empty の最大が低い
        cond_empty = metrics["topk_max_p_empty"] >= self.empty_stop_threshold
        cond_nonempty = metrics["topk_best_nonempty_p"] <= self.min_nonempty_prob
        stop = bool(cond_empty and cond_nonempty)

        metrics["cond_empty"] = bool(cond_empty)
        metrics["cond_nonempty"] = bool(cond_nonempty)
        metrics["stop"] = bool(stop)
        return stop, metrics


def summarize_candidates(candidate_infos: Sequence[Dict[str, Any]], topk: int = 10) -> Dict[str, Any]:
    """
    candidate_infos を best_p 降順で並べ、top-K の統計を返す。
    """
    if not candidate_infos:
        return {
            "num_candidates": 0,
            "topk_used": 0,
            "topk_best_nonempty_p": 0.0,
            "topk_max_p_empty": 0.0,
            "topk_mean_p_empty": 0.0,
            "topk_best_pos": None,
            "topk_max_empty_pos": None,
        }

    # best_p（non-empty最大）降順、同点なら pos の辞書順で安定化
    def _key(ci: Dict[str, Any]):
        pos = ci.get("pos", [10**9, 10**9, 10**9])
        return (-float(ci["best_p"]), int(pos[0]), int(pos[1]), int(pos[2]))

    ordered = sorted(candidate_infos, key=_key)
    k = int(max(1, min(topk, len(ordered))))
    top = ordered[:k]

    best_nonempty = float(top[0]["best_p"])
    best_pos = top[0].get("pos", None)

    # top-K 内の empty 最大
    max_empty = -1.0
    max_empty_pos = None
    sum_empty = 0.0
    for ci in top:
        pe = float(ci["p_empty"])
        sum_empty += pe
        if pe > max_empty:
            max_empty = pe
            max_empty_pos = ci.get("pos", None)

    mean_empty = float(sum_empty / k)

    return {
        "num_candidates": int(len(candidate_infos)),
        "topk_used": int(k),
        "topk_best_nonempty_p": float(best_nonempty),
        "topk_best_pos": best_pos,
        "topk_max_p_empty": float(max_empty),
        "topk_max_empty_pos": max_empty_pos,
        "topk_mean_p_empty": float(mean_empty),
    }

