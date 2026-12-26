"""No reader data. Check the exclusion rule and fixed mid-percentile arithmetic."""

import itertools

import numpy as np
import pytest

from onestroke_model.revision.gallery_layout import galleries, percentiles
from onestroke_model.revision.render_groups import group


def test_gallery_is_disjoint_on_every_character_and_order_invariant():
    ids = [f"{c}/{i}" for c, i in itertools.product((11, 23), range(21))]
    pairs = [("a", "11", "11/19", "11/7"), ("b", "23", "23/15", "23/1")]
    ref = galleries(ids, pairs)
    assert ref == galleries(ids[::-1], pairs[::-1])
    assert not any(i in ref["23"] for i in ("23/15", "23/16", "23/17", "23/1"))
    assert not any(i in ref["11"] for i in ("11/19", "11/20", "11/7"))
    assert len({group(i) for i in ref["23"]}) == len(ref["23"])
    with pytest.raises(ValueError):
        galleries(["23/1", "23/0", "23/15", "23/16", "23/17"], pairs[1:])


def test_mid_percentiles_ties_endpoints_and_fusion():
    calibration = np.repeat(np.array([0.1, 0.2, 0.2, 0.4])[:, None], 4, axis=1)
    item = np.array([0.0, 0.2, 0.5, 0.3])
    result = percentiles(calibration, item)
    assert result["gallery_form"] == 0
    assert result["gallery_layout_overlap"] == 0.5
    assert result["gallery_layout_ink"] == 1.0
    assert result["gallery_asds"] == 0.75
    assert result["gallery_joint"] == pytest.approx(1.25 / 3)
    assert result["gallery_ink"] == pytest.approx(1.75 / 3)
    with pytest.raises(ValueError):
        percentiles(calibration[:0], item)
