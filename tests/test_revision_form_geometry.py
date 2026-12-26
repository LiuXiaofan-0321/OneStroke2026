"""CPU-only geometric checks, with no experimental images or ratings."""

import numpy as np
import pytest

from onestroke_model.revision.form_geometry import GRIDS, score, soft_grid


def strokes(dx=0, beam=42, half_width=3):
    image = np.zeros((160, 160), dtype=np.uint8)
    t = half_width
    image[24:136, 78 + dx - t : 78 + dx + t] = 255
    image[beam - t : beam + t, 35:125] = 255
    image[90 - t : 90 + t, 20:140] = 255
    return image


def test_translation_is_distinct_from_internal_structure():
    a = strokes()
    translated = score(a, np.roll(a, 8, axis=0))
    assert all(v == pytest.approx(1) for v in score(a, a).values())
    assert translated["form_shape"] == pytest.approx(1)
    assert translated["form_canvas"] < 1


def test_movement_and_width_behave_sensibly():
    a, b = strokes(), strokes(20, 67)
    comparison = score(a, b)
    assert comparison == pytest.approx(score(b, a))
    assert all(0 <= v <= 1 for v in comparison.values())
    assert score(a, strokes(3, 44))["form_shape"] > comparison["form_shape"]
    widened = score(a, strokes(half_width=5))
    assert widened["form_shape"] > widened["form_canvas"] > comparison["form_canvas"]


def test_mass_is_preserved_at_boundaries():
    points = np.array([[0.0, 0], [2.0, 2], [-2.1, -2], [-1.1, 0.3]])
    for grid in GRIDS:
        weights = soft_grid(points, grid)
        assert weights.min() >= 0
        assert weights.sum() == pytest.approx(1)


def test_unusable_inputs_are_rejected():
    with pytest.raises(ValueError, match="two ink pixels"):
        score(strokes(), np.zeros_like(strokes()))
    with pytest.raises(ValueError, match="uint8"):
        score(strokes(), strokes().astype(np.float32))
