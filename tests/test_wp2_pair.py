import numpy as np
import pytest

from experiment.wp0_dev import budget_mask
from experiment.wp2_pair import crop, digest, isolate
from experiment.wp2_report import check_pair, paired_row, summarize


def test_square_calibration_isolation_preserves_measurements():
    y = np.ones((2, 48, 96), dtype=np.complex64)
    y[..., ~budget_mask(np.ones(96, bool), 2)] = 0
    before = digest(y)
    large, a = isolate(y, 24)
    small, b = isolate(y, 16)
    assert a != b and before == digest(y)
    assert np.count_nonzero(large) == 2*24*24
    assert np.count_nonzero(small) == 2*16*16
    assert y[:, :, 36:60].all() and not small[:, :, 36:40].any()
    y[:, 12:16, 40:56] *= 2
    y[:, 16:32, 36:40] *= 2
    assert isolate(y, 16)[1] == b and isolate(y, 24)[1] != a


def test_delta_is_in_percentage_points_and_failures_stay_in_table():
    meta = dict(zf_nrmse=.20)
    base = dict(ok=True, nrmse=.12)
    row = paired_row(meta, base, dict(ok=True, nrmse=.13))
    fail = paired_row(meta, base, dict(ok=False, reason="empty maps"))
    assert row["gain24_pp"] == pytest.approx(8)
    assert row["relative_gain24_pct"] == pytest.approx(40)
    assert row["delta_pp"] == pytest.approx(1)
    assert fail["delta_pp"] is None and fail["cal16_reason"] == "empty maps"
    assert summarize([row, fail], "delta_pp")["count"] == 1


def test_report_detects_input_and_block_mismatches():
    k = np.ones((2, 48, 96), dtype=np.complex64)
    mask = budget_mask(np.ones(96, bool), 2)
    k[..., ~mask] = -1-2j  # multiplication can produce negative zero off Omega
    idx = np.flatnonzero(mask).tolist()
    y, ref = k*mask, np.ones((32, 32))
    meta = dict(id="fixture", coils=2, R=2, pe_indices=idx, sampled=len(idx),
                mask_sha=digest(mask), y_sha=digest(y), ref_sha=digest(ref), zf_sha="shared")
    runs = [dict(meta, ok=True, block=w, block_sha=digest(crop(y, (w, w))),
                 block_ro_pe=[[d//2-w//2, d//2+w//2] for d in k.shape[-2:]],
                 solver_input_equal=True, finite_maps=True, crop_support_fraction=.5,
                 stop="relative tolerance", rel_residual=1e-6) for w in (24,16)]
    check_pair(meta, runs, k, ref, idx)
    for key in ("y_sha", "ref_sha", "zf_sha", "mask_sha", "block_sha"):
        bad = [runs[0], dict(runs[1], **{key:"mismatch"})]
        with pytest.raises(ValueError):
            check_pair(meta, bad, k, ref, idx)
