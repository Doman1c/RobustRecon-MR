import numpy as np
import pytest

from experiment.wp2_crop import split_maps
from experiment.wp2_crop_report import decompose


def test_strict_greater_than_and_common_coefficients():
    eig = np.array([[.89, .90, .91], [.95, .951, .99]])
    loose = np.zeros((2, 2, 3), complex)
    loose[0] = 1j * (eig > .90)
    original = loose.copy()
    strict, other = split_maps(loose, eig)
    np.testing.assert_array_equal(other, original)
    np.testing.assert_array_equal(strict, original * (eig > .95))
    assert np.count_nonzero(strict) == 2
    assert np.count_nonzero(other) == 4


def test_inconsistent_support_detected():
    with pytest.raises(ValueError, match="Inconsistent"):
        split_maps(np.ones((1, 3, 3)), np.full((3, 3), .89))


def test_region_changes_add_up_and_lost_is_distinct():
    ref = np.ones(4)
    a = np.array([True,False,False,True])
    b = np.array([True,True,False,False])
    old = np.array([1.,0,0,1])
    new = np.array([.5,1.,0,0])
    parts, groups = decompose("test",ref,a,old,new,a,b)
    assert all(mask.sum()==1 for mask in groups.values())
    assert {p["region"]:p["delta_sse"] for p in parts} == {
        "retained":.25, "added":-1, "outside":0, "lost":1}
    assert sum(p["delta_per_1k"] for p in parts)==62.5
