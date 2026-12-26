"""Outcome-blind checks for geometry, activity masks and the completed pair file."""

import numpy as np

from onestroke_model.revision.family_layout import compare, describe, family_shares


def fixture():
    ink = np.zeros((160, 160), np.uint8)
    ink[60:65, 45:110] = 255
    ink[75:115, 80:85] = 255
    p = np.zeros((3, 3, 160, 160), np.uint8)
    p[:, :, 60:65, 45:110] = 128
    p[:, :, 75:115, 80:85] = 64
    return ink, p


def test_equality_symmetry_and_centering():
    ink, p = fixture()
    a = describe(ink, p)
    shifted = describe(np.roll(ink, 4, axis=-1), np.roll(p, 4, axis=-1))
    assert all(x == 1 for x in compare(a, a).values())
    assert np.allclose(list(compare(a, shifted).values()), 1, atol=1e-12, rtol=0)
    changed = describe(ink.T, p.swapaxes(-1, -2))
    assert compare(a, changed) == compare(changed, a)
    assert all(0 < x < 1 for x in compare(a, changed).values())


def test_family_identity_matters_even_with_same_silhouette():
    ink, p = fixture()
    a = describe(ink, p)
    q = np.where(p == 128, 64, np.where(p == 64, 128, 0)).astype(np.uint8)
    result = compare(a, describe(ink, q))
    assert result["layout_ink"] == 1
    assert result["layout_family"] < result["layout_overlap"] < 1
    assert result["layout_overlap"] == result["layout_projection"]
    blank = describe(ink.T, np.zeros_like(p))
    assert len(set(compare(a, blank).values())) == 1


def test_split_before_pooling_and_ignore_endpoint():
    packed = np.array([[192, 0], [128, 4], [0, 196]], dtype=np.uint8)
    assert np.allclose(family_shares(packed), [[0.5, 1 / 6, 0, 0, 0], [1 / 6, 1 / 6, 0, 0, 0]])
