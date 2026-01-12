from __future__ import annotations

import torch

from mivox.generation.scoring import score_from_logits


def test_score_from_logits_ignores_special_and_picks_best_nonempty():
    # V=6, special: empty=0, pad=4, mask=5
    # best non-special should be idx=3
    logits = torch.tensor([5.0, 0.0, 1.0, 2.0, 9.0, 8.0])  # pad/mask are high but must be ignored
    out = score_from_logits(logits, empty_z=0, pad_z=4, mask_z=5, temperature=1.0, topk_report=6)
    assert out["best_z"] == 3
    assert 0.0 <= out["p_empty"] <= 1.0
    assert out["best_p"] > 0.0


def test_score_from_logits_temperature_changes_distribution_but_keeps_best_when_order_preserved():
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0, -10.0, -10.0])  # empty=0, pad=4, mask=5
    out1 = score_from_logits(logits, empty_z=0, pad_z=4, mask_z=5, temperature=1.0, topk_report=3)
    out2 = score_from_logits(logits, empty_z=0, pad_z=4, mask_z=5, temperature=2.0, topk_report=3)
    assert out1["best_z"] == 3
    assert out2["best_z"] == 3
    assert out1["best_p"] != out2["best_p"]
