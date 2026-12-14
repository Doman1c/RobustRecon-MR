import numpy as np
import pytest

from experiment.wp0_dev import budget_mask, budget_row, half_up
from experiment.wp0_slice import center_run


@pytest.mark.parametrize("width", [320, 392, 396])
@pytest.mark.parametrize("target", [2, 4])
def test_exact_budget_and_calibration(width, target):
    support = np.ones(width, dtype=bool)
    row, indices = budget_row("test", support, target, 12)
    assert len(set(indices)) == len(indices) == width // target
    assert row["effective_R"] == target
    assert row["center_lines"] == row["acs"] == 24
    assert sum(row[b] for b in ("inner_neg", "inner_pos", "outer_neg", "outer_pos")) == len(indices)-24
    assert row["H10"] == (len(indices)-24 + 5)//10
    assert row["H20"] == (2*(len(indices)-24) + 5)//10
    assert row["R_theta20"] == width/(len(indices)-row["H20"])
    assert row["line_gate20"]
    assert indices == np.flatnonzero(budget_mask(support, target)).tolist()


def test_support_count_and_half_up():
    support = np.ones(128, dtype=bool)
    support[:10] = False
    sampled = budget_mask(support, 4)
    assert sampled.sum() == 30 and not sampled[:10].any()
    assert center_run(sampled) == [52, 76]
    assert half_up(75, 10) == 8


def test_no_borrowing_for_missing_center_or_small_budget():
    support = np.ones(128, dtype=bool)
    support[64] = False
    with pytest.raises(ValueError):
        budget_mask(support, 2)
    with pytest.raises(ValueError):
        budget_mask(np.ones(80, dtype=bool), 4)
