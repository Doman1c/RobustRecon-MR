"""In-memory fixtures only. No real data is needed by pytest."""
import h5py
import numpy as np
import pytest

from experiment.wp0_slice import audit, center_run, measurement
from simulation.fft import ifft2c
from simulation.sense import rss


SPACE = """<matrixSize><x>32</x><y>24</y></matrixSize>
<fieldOfView_mm><x>32</x><y>24</y></fieldOfView_mm>"""
HEADER = f"""<ismrmrdHeader xmlns="urn:test">
<acquisitionSystemInformation><receiverChannels>2</receiverChannels></acquisitionSystemInformation>
<encoding><trajectory>cartesian</trajectory>
<encodedSpace>{SPACE}</encodedSpace><reconSpace>{SPACE}</reconSpace>
<encodingLimits><kspace_encoding_step_1>
<minimum>0</minimum><center>12</center><maximum>23</maximum>
</kspace_encoding_step_1></encodingLimits>
<parallelImaging><accelerationFactor><kspace_encoding_step_1>1</kspace_encoding_step_1>
</accelerationFactor></parallelImaging></encoding></ismrmrdHeader>"""


@pytest.mark.parametrize("case", ["complete", "no_xml", "missing_line", "mask_conflict"])
def test_retrospective_gate(case):
    with h5py.File("fixture.h5", "w", driver="core", backing_store=False) as f:
        f["kspace"] = np.ones((1, 2, 32, 24), dtype=np.complex64)
        if case != "no_xml":
            f["ismrmrd_header"] = HEADER
        if case == "missing_line":
            f["kspace"][0, :, :, 12] = 0
        if case == "mask_conflict":
            f["mask"] = np.arange(24) % 2
        report, preview, k = audit(f, 0)
        assert preview.shape == (32, 24)
        assert not report["reference_checked"]
        assert (k is not None) == (case == "complete")


@pytest.mark.parametrize("case", ["full", "native", "unexplained", "bad_ref", "no_ref"])
def test_input_selection(case):
    with h5py.File("fixture.h5", "w", driver="core", backing_store=False) as f:
        k = np.ones((2, 32, 40), dtype=np.complex64)
        ref = rss(ifft2c(k))
        if case in ("native", "unexplained"):
            k[..., :6] = 0
        if case == "native":
            f["mask"] = np.any(k != 0, axis=(0, 1))
        if case != "no_ref":
            f["reconstruction_rss"] = ref[None] * (2 if case == "bad_ref" else 1)
        f["kspace"] = k[None]
        f["ismrmrd_header"] = (HEADER.replace(">24<", ">40<").replace(">23<", ">39<")
                               .replace(">12<", ">20<"))
        report, _, data = audit(f, 0)
        if case == "unexplained":
            assert data is None and "gaps" in report["reason"]
            return
        assert report["reference_checked"] == (case == "full")
        y, mask = measurement(data, report["mode"])
        assert not y.flags.writeable
        if case == "full":
            assert report["mode"] == "retrospective"
            assert mask.sum() == 32 and center_run(mask) == [7, 32]
        else:
            assert report["mode"] == "native"
            np.testing.assert_array_equal(y, k)


def test_periodic_neighbor_is_not_extra_calibration():
    y, mask = measurement(np.ones((2, 32, 392), dtype=np.complex64), "retrospective")
    assert mask.sum() == 208
    assert center_run(mask) == [183, 208]
    assert mask[184:208].all()
    assert not y[..., ~mask].any()
