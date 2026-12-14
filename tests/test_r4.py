import numpy as np
import pytest

from experiment.wp0_dev import budget_row
from experiment.wp2_compare import contrast, regions
from experiment.wp2_r4 import foreground, measure
from experiment.wp2_report import summarize


def test_paired_interaction_excludes_failed_rows():
    rows = []
    for x, y in ((0, 2), (2, 8), (6, 4), (12, None)):
        row = dict(r2_cg24_nrmse=.1, r4_cg24_nrmse=.2,
                   r2_cg16_nrmse=.1+x/100, r4_cg16_nrmse=None if y is None else .2+y/100)
        contrast(row)
        rows.append(row)
    s = summarize(rows, "interaction_pp")
    assert rows[-1]["interaction_pp"] is None
    assert s["count"] == 3 and s["median"] == pytest.approx(2)
    assert s["positive"] == 2 and s["negative"] == 1


def test_foreground_and_additive_decomposition():
    ref = np.array([[1., 1.], [.1, .1]])
    fg, t = foreground(ref)
    assert t == pytest.approx(.2)
    assert fg.tolist() == [[True, True], [False, False]]
    active = np.array([[True, False], [False, True]])
    zf = ref * .9
    cg = ref * active
    result, parts = regions("sample",ref,fg,dict(zf=zf,cg24=cg),dict(cg24=active))
    assert result[1]["zero_fraction_of_fg"] == .5
    assert result[1]["zero_sse_fraction"] == 1
    assert result[0]["fg_nrmse"] == pytest.approx(.1)
    assert result[0]["bg_nrmse"] == pytest.approx(.1)
    assert len(parts)==4
    assert sum(p["extra_per_1k"] for p in parts) == pytest.approx(490)


@pytest.mark.parametrize("n", [320,392,396])
def test_measurement_uses_frozen_indices_and_all_center_lines(n):
    k = np.full((2,32,n), 1+2j)
    row, indices = budget_row("sample",np.ones(n,bool),4,2)
    y, mask = measure(k,4,row,indices)
    assert mask.sum()*4 == n and not y.flags.writeable
    assert np.array_equal(y[:,:,n//2-12:n//2+12], k[:,:,n//2-12:n//2+12])
    with pytest.raises(ValueError):
        measure(k,4,row,indices[:-1])
