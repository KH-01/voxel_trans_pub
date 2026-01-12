from __future__ import annotations

from mivox.generation.stop_criteria import EmptyDominantStopper


def _ci(best_p: float, p_empty: float, pos=(0, 0, 0)):
    return {"best_p": float(best_p), "p_empty": float(p_empty), "pos": list(pos)}


def test_empty_dominant_stop_warmup_blocks():
    stopper = EmptyDominantStopper(
        empty_stop_threshold=0.95,
        min_nonempty_prob=0.02,
        min_steps_before_stop=10,
        topk=5,
    )
    # 条件を満たしていても warmup 中は止まらない
    cands = [_ci(0.01, 0.99, (1, 1, 1)) for _ in range(20)]
    stop, m = stopper.should_stop(step=0, candidate_infos=cands)
    assert stop is False
    assert m["warmup_active"] is True


def test_empty_dominant_stop_triggers_after_warmup():
    stopper = EmptyDominantStopper(
        empty_stop_threshold=0.95,
        min_nonempty_prob=0.02,
        min_steps_before_stop=3,
        topk=5,
    )

    # topK 内で non-empty が弱く、かつ empty 最大が高い
    cands = [
        _ci(0.015, 0.10, (0, 0, 0)),
        _ci(0.019, 0.20, (0, 0, 1)),
        _ci(0.018, 0.97, (0, 1, 0)),  # empty が高い候補
        _ci(0.017, 0.30, (1, 0, 0)),
        _ci(0.016, 0.40, (1, 1, 1)),
        _ci(0.001, 0.99, (2, 2, 2)),  # topK に入るかは best_p 次第
    ]
    stop, m = stopper.should_stop(step=3, candidate_infos=cands)
    assert stop is True
    assert m["warmup_active"] is False
    assert m["cond_empty"] is True
    assert m["cond_nonempty"] is True


def test_empty_dominant_stop_not_triggered_if_nonempty_is_strong():
    stopper = EmptyDominantStopper(
        empty_stop_threshold=0.95,
        min_nonempty_prob=0.02,
        min_steps_before_stop=0,
        topk=5,
    )
    # non-empty が強いので止めない
    cands = [
        _ci(0.50, 0.99, (0, 0, 0)),
        _ci(0.40, 0.98, (0, 0, 1)),
        _ci(0.30, 0.97, (0, 1, 0)),
    ]
    stop, m = stopper.should_stop(step=10, candidate_infos=cands)
    assert stop is False
    assert m["cond_empty"] is True
    assert m["cond_nonempty"] is False


def test_empty_dominant_stop_not_triggered_if_empty_is_low():
    stopper = EmptyDominantStopper(
        empty_stop_threshold=0.95,
        min_nonempty_prob=0.02,
        min_steps_before_stop=0,
        topk=5,
    )
    # empty が閾値未満なので止めない
    cands = [
        _ci(0.01, 0.80, (0, 0, 0)),
        _ci(0.015, 0.90, (0, 0, 1)),
        _ci(0.019, 0.94, (0, 1, 0)),
    ]
    stop, m = stopper.should_stop(step=10, candidate_infos=cands)
    assert stop is False
    assert m["cond_empty"] is False
    assert m["cond_nonempty"] is True
