"""Small synthetic checks for the transfer and rating follow-up."""

import numpy as np
import pytest

from onestroke_model.revision import structure_followup as scores
from onestroke_model.revision import transfer_followup as fusion
from onestroke_model.revision.common import fold_of
from onestroke_model.revision.pixels import counts


def test_cdf_does_not_use_held_character_and_replays_resampling():
    rng = np.random.default_rng(2)
    groups = np.repeat([str(i) for i in range(40)], 3)
    x = {
        k: rng.integers(1, 10, size=len(groups)).astype(float)
        for keys in (
            *scores.COMBINATIONS.values(),
            *scores.REGRESSIONS.values(),
            ("mass_ink", "mass_overlap"),
        )
        for k in keys
    }
    y = rng.normal(size=len(groups))
    original, _ = scores.combine(x, y, groups)
    test = np.array([fold_of(c) == 0 for c in groups])
    y[test] = 10000
    changed, _ = scores.combine(x, y, groups)
    for k in original:
        np.testing.assert_allclose(changed[k][test], original[k][test], rtol=0, atol=1e-14)
    w = rng.integers(0, 3, size=(1, len(groups)))
    indices = np.repeat(np.arange(len(groups)), w[0])
    expanded, _ = scores.combine({k: v[indices] for k, v in x.items()}, y[indices], groups[indices])
    refit = scores.recalibrate(x, groups, w)
    for k in ("canvas_joint", "canvas_ink"):
        np.testing.assert_allclose(refit[k][0, indices], expanded[k])
    with pytest.raises(ValueError):
        scores.keyed([{"pair_id": "dupe"}] * 150)


def test_joint_decision_uses_both_views_without_target():
    r = {k: 1 for k in (*fusion.VIEWS, "soft", "svm")}
    for key in ("p", "tone_p", "raw_p", "shape_", "geometry_", "svm_"):
        p = [0.55, 0.42, 0.01, 0.01, 0.01] if key.endswith("p") else [0.05, 0.85, 0.05, 0.03, 0.02]
        r.update({key + str(i + 1): x for i, x in enumerate(p)})
    result = fusion.decisions(r)
    assert result["shape_fusion"] == 2 and result["soft"] == 1
    assert result == fusion.decisions({**r, "family": 5})
    with pytest.raises(ValueError, match="Invalid"):
        fusion.decisions({**r, "p3": -1})


def test_registration_maps_only_observed_residual_and_counts_are_compatible():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from onestroke_model.revision import normalized_transfer as nt

    im = np.full((512, 512), 255, np.uint8)
    im[80:200, 120:150] = 0
    im[220:290, 60:240] = 0
    user = im.copy()
    user[80:200, 120:150] = 255
    user = np.roll(user, 12, axis=1)
    a, b = nt.residual_regions(
        [im, user], {"scale": 1, "degrees": 0, "dx": 12, "dy": 0, "changed_pixels": 3600}
    )
    assert a.sum() == 3600 and a[80:200, 120:150].all() and not b.any()
    images, transform, pale = nt.views(im)
    assert pale == 0 and np.array_equal(images[0], im)
    # Restore continuous values before thresholding, exactly as for probabilities.
    restored = nt.restore(1.0 - images[4:5].astype(np.float32) / 255, transform)[0]
    assert ((restored > 0.5) == (im < 240)).mean() > 0.999
    rng = np.random.default_rng(3)
    p, t = rng.random((2, 5, 37, 43)) < 0.3
    assert nt.image_counts(p, t) == counts(
        np.moveaxis(p, 0, -1), np.moveaxis(t, 0, -1), endpoint=False
    )


def test_mass_preserves_unassigned_and_multiple_labels():
    pytest.importorskip("cv2")
    from onestroke_model.revision.registered_mass import compare, maps

    image = np.zeros((160, 160), np.uint8)
    image[20:60, 70:95] = 255
    packed = np.zeros((3, 160, 160), np.uint8)
    packed[:, 30:50, 70:95] = 192
    m = maps(image, packed)
    np.testing.assert_allclose(m.sum(-1), image / 255)
    assert m[20, 70, 5] == 1 and m[40, 70, 0] == m[40, 70, 1] == 0.5
    shifted = np.roll(m, -4, axis=1)
    assert compare(m, shifted, (0, 1, 12.5, 0))["mass_overlap"] == pytest.approx(1.0)
    assert compare(m, shifted, (0, 1, 0, 0))["mass_overlap"] < 1
