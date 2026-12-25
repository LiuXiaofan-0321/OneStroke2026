import numpy as np
import pytest

from onestroke_model.revision.pixels import ablation, counts, pooled
from onestroke_model.revision.registration import (
    best_extensions,
    dense_candidates,
    raster_clipping,
    translated_iou,
)
from onestroke_model.style_scoring import _centroid, _ink, _iou, _scale_rotate, _translate
from onestroke_model.visible_residual import (
    Warp,
    attributed_mass,
    cell_mass,
    cover,
    dominant_family,
    refine_translation,
    region_scores,
    strongest_translation,
)


def test_linear_fft_matches_brute_force_and_translation_iou():
    rng = np.random.default_rng(611)
    for shape in [(29, 40), (48, 61), (33, 33)]:
        a, b = rng.random((2, *shape)) < 0.22
        scores = []
        for dy, dx in np.ndindex(13, 13):
            dx -= 6
            dy -= 6
            shifted = _translate(b, dx, dy)
            scores.append((-np.count_nonzero(shifted & a), dx * dx + dy * dy, dy, dx))
            assert translated_iou(a, a.sum(), b, dx, dy) == pytest.approx(_iou(a, shifted))
        _, _, dy, dx = min(scores)
        assert strongest_translation(a, b, 6) == Warp(1.0, 0.0, dx, dy)
        base = Warp(1.0, 0.0, 0, 0)
        result = refine_translation(a, b, base, radius=6)
        assert _iou(a, result.apply(b)) >= _iou(a, b)
        assert strongest_translation(a, a, 6) == base
        assert refine_translation(a, a, base, radius=6) == base


def test_visible_mass_conserves_overlaps_and_preserves_abstention():
    a = np.zeros((7, 8), bool)
    b = np.zeros_like(a)
    a[1, 2] = a[3, 2] = a[3, 4] = b[1, 2] = b[5, 3] = True
    u = np.zeros((*a.shape, 5), bool)
    r = np.zeros_like(u)
    u[3, 2, :3] = True
    r[5, 3, 2:] = True
    mass = attributed_mass(a, b, u, r)
    np.testing.assert_allclose(mass.sum(2), [cell_mass(b & ~a), cell_mass(a & ~b)])
    assert mass.sum() == pytest.approx(3)
    assert mass[..., 5].sum() == 1
    assert dominant_family(mass) == 3
    assert attributed_mass(a, b, u, r, split=False).sum() == 7
    assert dominant_family(attributed_mass(a, a, u, r)) == 0
    assert attributed_mass(a, a, u, r).sum() == 0


def test_grid_boundaries_and_no_unsupported_success():
    for h, w in [(5, 8), (500, 500), (512, 512)]:
        expected = [
            ((y + 1) * h // 3 - y * h // 3) * ((x + 1) * w // 3 - x * w // 3)
            for y, x in np.ndindex(3, 3)
        ]
        np.testing.assert_array_equal(cell_mass(np.ones((h, w), bool)), expected)
    assert cover([1, 1, 8], 0.9) == {0, 2}
    assert not cover([0, 0, 0])
    assert cover([2, 3, 0], 1) == {0, 1}
    assert region_scores(set(), {0, 1}) == {"exact": 0, "iou": 0.0, "hit": 0, "f1": 0.0}
    assert region_scores({2, 3}, {1, 2})["iou"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        region_scores({1}, set())


def test_nested_grid_includes_production_and_matches_exhaustive_extension():
    assert len(set(dense_candidates())) == 425 - 63
    assert not any(0.8 <= s <= 1.2 and abs(a) <= 3 for s, a in dense_candidates())
    ref = np.zeros((47, 47, 6), bool)
    ref[10:27, 16:25, 0] = True
    ref[19:22, 11:36, 1] = True
    a = Warp(1.25, 8.0, 1, 2).apply(_ink(ref))
    score, warp = best_extensions(ref, [a], [(0.0, Warp(1.0, 0.0, 0, 0))])[0]
    x, y = _centroid(a)
    best = 0
    for scale, angle in dense_candidates():
        cand = _scale_rotate(_ink(ref), scale, angle)
        cx, cy = _centroid(cand)
        best = max(best, _iou(a, _translate(cand, round(x - cx), round(y - cy))))
    assert score == pytest.approx(best)
    assert score == pytest.approx(_iou(a, warp.apply(_ink(ref))))


def test_oversized_canvas_detects_intermediate_loss():
    a = np.zeros((60, 60), bool)
    a[10:16, 10:16] = True
    assert not raster_clipping(a, 1.0, 0)
    assert raster_clipping(a, 1.0, 0, dx=-13)
    assert not raster_clipping(a, 1.0, 0, dx=-10)
    a[0, 0] = True
    assert raster_clipping(a, 1.2, 0)
    assert raster_clipping(a, 1.0, 10)


def test_crossing_vs_ink_and_paired_counts():
    y = np.zeros((8, 8, 6), bool)
    y[2:6, :, 0] = y[1:2, :, 2:] = y[:, 3, 1] = True
    p = y.copy()
    p[2:6, 3, 1] = False
    rows = []
    for name, mask in [("overlap", y), ("exclusive", p)]:
        for i in range(2):
            rows.append(
                {"sample_id": str(i), "cluster": i, "seed": 0, "variant": name, **counts(mask, y)}
            )
    result = ablation(rows, reps=12)
    contrasts = result["contrasts"]["overlap - exclusive"]
    assert contrasts["ink"]["estimate"] == 0
    assert contrasts["exact_overlap"]["estimate"] > 0
    assert pooled(rows[:2], reps=10)[0]["estimates"]["macro"]["estimate"] == 1
    with pytest.raises(ValueError, match="paired"):
        ablation(rows[:-1], reps=8)


def test_removal_never_deletes_shared_ink():
    pytest.importorskip("torch")
    from onestroke_model.revision.transfer import Case, removal, visible_strokes

    a = np.zeros((120, 120), bool)
    b = a.copy()
    a[30:90, 55:65] = True
    b[55:65, 30:90] = True
    img = 255 * (~(a | b)).astype(np.uint8)
    gt = np.zeros((120, 120, 5), bool)
    gt[..., 0] = a
    gt[..., 2] = b
    case = Case("fixed", "g", img, gt, [(4, 1, 19, a), (5, 3, 8, b)])
    support = list(visible_strokes(case))
    assert len(support) == 2
    for _, _, _, mask in support:
        assert not (a & b & mask).any()
    u, truth, meta = removal(case)
    assert truth.any() and meta["family"] in (1, 3)
    assert abs(meta["dx"]) + abs(meta["dy"]) == 12
    np.testing.assert_array_equal(u, removal(case)[0])


def test_model_and_output_ablations_control_for_union():
    torch = pytest.importorskip("torch")
    from onestroke_model.revision.crossfit import (
        VARIANTS,
        exclusive_target,
        objective,
        partition,
        predict,
    )

    labels = torch.rand((2, 6, 16, 16)) > 0.8
    labels[:, 0, 2, 2] = labels[:, 1, 2, 2] = True
    soft = exclusive_target(labels[:, :5].float())
    torch.testing.assert_close(soft.sum(1), torch.ones((2, 16, 16)))
    logits = torch.randn(labels.shape, requires_grad=True)
    for variant in VARIANTS:
        result = objective(logits, labels.float(), variant)
        assert torch.isfinite(result)
        grad = torch.autograd.grad(result, logits)[0]
        assert torch.isfinite(grad).all()
        if variant == "no_endpoint":
            assert not grad[:, 5].any()
    assert predict(logits, "exclusive")[:, :5].sum(1).max() <= 1
    ids = [f"{i}/{k}" for i in range(40) for k in (0, 1)]
    for f in range(5):
        tr, te, train_chars, test_chars = partition(ids, f)
        assert not set(train_chars) & set(test_chars)
        assert len(tr) + len(te) == len(ids)


def test_multiple_comparisons_adjust_in_original_order():
    from onestroke_model.revision.historical import holm

    np.testing.assert_allclose(holm([0.03, 0.01, 0.50, 0.02]), [0.06, 0.04, 0.5, 0.06])


def test_natural_attribution_distribution_and_geometry():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    pytest.importorskip("skimage")
    from onestroke_model.revision.natural import allocation_score, local_features, shares

    active = np.array([[1, 1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0]])
    v = shares(active)
    np.testing.assert_allclose(v.sum(1), 1)
    np.testing.assert_allclose(v[:, 5], [0, 0, 1])
    assert allocation_score(v, v) == pytest.approx(1.0)
    assert allocation_score(np.zeros_like(v), v) == 0.0
    mask = np.ones((90, 90), bool)
    features = local_features(mask, np.array([45]), np.array([45]))[0]
    assert len(features) == 20
    np.testing.assert_allclose(features[:7], [0.5, 0.5, 1.0, 0.0, 0.0, 5 / 12, 5 / 12], rtol=1e-5)


def test_placement_stress_uses_same_warp_for_control():
    pytest.importorskip("torch")
    pytest.importorskip("skimage")
    pytest.importorskip("sklearn")
    from onestroke_model.revision.stress import stress_pair
    from onestroke_model.revision.transfer import THRESHOLD, Case

    y = np.zeros((100, 100, 5), bool)
    y[10:32, 30:40, 0] = True
    y[60:65, 20:80, 2] = True
    x = 255 * (~y.any(2)).astype(np.uint8)
    case = Case("fixture", "fixture", x, y, [(0, 1, 19, y[..., 0]), (1, 3, 8, y[..., 2])])
    _, control, user, change, scale, degrees, _ = stress_pair(case)
    assert scale in (0.975, 1.025) and abs(degrees) == 1.5
    assert change.any()
    np.testing.assert_array_equal((control < THRESHOLD) ^ (user < THRESHOLD), change)


def test_coco_empty_crowd_record_cannot_supply_edit_support():
    pytest.importorskip("torch")
    pytest.importorskip("pycocotools")
    from onestroke_model.revision.transfer import coco_mask

    assert not coco_mask({"counts": [14400], "size": [120, 120]}, 120, 120).any()
    nonempty = coco_mask({"counts": [2, 4, 10], "size": [4, 4]}, 4, 4)
    assert nonempty.shape == (4, 4) and nonempty.sum() == 4
    polygon = coco_mask([[1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0, 1.0]], 6, 6)
    assert polygon.sum() == 9
