"""Invariants of visible evidence, pairing and parser-free controls."""

import numpy as np
import pytest

from onestroke_model.revision.allocation_summary import summarize
from onestroke_model.revision.common import SEEDS

pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("skimage")

from onestroke_model.revision.context_controls import orientation
from onestroke_model.revision.heldout_allocation import compare, pixel_match


def test_orientation_uses_image_coordinates():
    a = np.zeros((9, 9), bool)
    assert orientation(a) == 0
    a[4, :] = True
    assert orientation(a) == 3
    assert orientation(a.T) == 1
    assert orientation(np.eye(9)) == 4
    assert orientation(np.fliplr(np.eye(9))) == 2
    assert orientation(np.ones((9, 9), bool)) == 5


def test_credit_of_exclusive_labels_and_background():
    y = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 1, 1], [0, 0, 0, 0, 0]], bool)
    p = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]], bool)
    np.testing.assert_allclose(pixel_match(p, y), (3, 1 + 0.5 + 1 / 3, 2, 0.5 + 1 / 3))
    np.testing.assert_allclose(pixel_match(y, y), (3, 3, 2, 2))
    assert pixel_match(p[:0], y[:0]) == (0, 0, 0, 0)
    with pytest.raises(ValueError):
        pixel_match(p[:, :3], y)


def test_singletons_outweigh_crossings_in_pooled_metric():
    u = np.zeros((5, 5), bool)
    r = u.copy()
    u[0, 1] = True
    r[2, 1:4] = True
    gu = np.zeros((*r.shape, 5), bool)
    gr = gu.copy()
    gu[0, 1, 0] = True
    gr[2, 1:4, 2] = True
    gr[2, 2, 0] = True
    projected = gr.copy()
    projected[2, 2, 0] = False
    dense = compare(u, r, gu, gr, gu, gr)
    one = compare(u, r, gu, gr, gu, projected)
    assert dense["visible"] == 1 and dense["crossings"] == 1
    assert dense["shared"] == 4
    assert one["shared_crossings"] == 0.5 and one["shared"] == 3.5
    rows = []
    for head, d in (("overlap", dense), ("single_label_decode", one)):
        for seed in SEEDS:
            for c in ("0", "1"):
                rows.append(
                    {
                        "variant": head,
                        "seed": seed,
                        "char": c,
                        "candidate": c + "a",
                        "reference": c + "b",
                        **d,
                    }
                )
    out = summarize(rows, reps=32)
    assert out["pixels"] == 8 and out["crossings"] == 2
    d = out["contrasts"]["overlap - single_label_decode"]
    assert d["pixel_agreement"]["estimate"] == 0.125
    assert d["crossing_agreement"]["ci95"] == [0.5, 0.5]
    with pytest.raises(ValueError):
        summarize(rows[:-1], reps=8)
    with pytest.raises(ValueError):
        summarize(rows[:-1] + [dict(rows[-1], pixels=7)], reps=8)
