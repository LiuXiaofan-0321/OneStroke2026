"""Deterministic diagnostic tests. No real images or new judgments are needed."""

import numpy as np
import pytest

from onestroke_model.revision import external_head_summary as heads
from onestroke_model.revision.pixels import counts, metrics
from onestroke_model.revision.transfer_errors import decisions, partitions


def test_true_ink_partition_checks_label_and_union_constraints():
    row = {
        "cluster": "g",
        "main_ink_true": 10,
        "main_ink_tp": 6,
        "main_exact_singleton": 3,
        "main_exact_overlap": 1,
    }
    d = partitions([row, {**row, "cluster": "h"}], reps=13)
    assert d["counts"] == {"missing": 8, "different": 4, "exact": 8}
    assert d["fractions"]["different"]["estimate"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="partition"):
        partitions([row, {**row, "cluster": "h", "main_ink_tp": 11}], reps=5)


def test_majority_gate_counts_unsupported_answers_and_keeps_denominators_paired():
    a = {
        "cluster": "one",
        "family": 3,
        "extra_predicted_label": 3,
        "extra_svm_label": 1,
        "extra_svm": 0,
        "extra_attributed": 1,
        "extra_unassigned": 0.2,
    }
    b = {
        **a,
        "cluster": "two",
        "extra_predicted_label": 0,
        "extra_attributed": 0,
        "extra_svm_label": 3,
        "extra_svm": 1,
        "extra_unassigned": 1,
    }
    c = {**b, "cluster": "three", "extra_predicted_label": 5, "extra_unassigned": 0.5}
    d = decisions([a, b, c], reps=100)
    assert d["assigned_majority"]["retained"]["n"] == 1
    assert d["no_parser_label"] == 1 and d["svm_correct_only"] == 2
    assert d["confusion_parser"][2] == [1, 0, 0, 1, 0, 1]
    assert d["statistics"]["retained_difference"]["estimate"] == 1
    assert d["statistics"]["omitted_difference"]["estimate"] == -1
    assert d["statistics"]["retained_difference"]["valid_draws"] < 100
    other = decisions([b, c], reps=100)
    assert other["statistics"]["retained_parser"] == {
        "estimate": None,
        "ci95": None,
        "valid_draws": 0,
    }


def _paired_counts():
    """Every image has all five labels, a crossing and singleton pixels."""
    rows = []
    for i in range(5):
        y = np.eye(5, dtype=bool)[None, :, :]
        y[0, 0, 1] = True
        for fold in range(2):
            full = y.copy()
            if fold and i != 4:
                full[0, 2] = False
            projected = full.copy()
            projected[0, 0, 1] = False
            exclusive = projected.copy()
            exclusive[0, 1, 0] = True
            exclusive[0, 1, 1] = False
            for k, v in zip(heads.HEADS, (full, projected, exclusive), strict=True):
                rows.append(
                    {
                        "sample_id": f"w-{i}",
                        "seed": 11,
                        "fold": fold,
                        "variant": k,
                        **counts(v, y, endpoint=False),
                    }
                )
    return rows


def test_external_head_summary_pairs_each_fit_before_averaging(tmp_path, monkeypatch):
    rows = _paired_counts()
    monkeypatch.setattr(heads, "EVIDENCE", tmp_path / "test.csv.gz")
    heads.write_counts(rows)
    actual = heads.source_summary(heads.read_counts(), fits=[(11, 0), (11, 1)], reps=41)
    a = actual["variants"]["overlap"]
    assert a["exact_overlap"]["estimate"] == 1
    assert a["missing"]["estimate"] == pytest.approx(4 / 50)
    assert actual["contrasts"]["overlap - single_label_decode"]["ink"]["ci95"] == [0, 0]
    assert actual["variants"]["exclusive"]["overlap"]["estimate"] == 0
    expected = []
    for fold in range(2):
        selected = [r for r in rows if r["fold"] == fold and r["variant"] == "overlap"]
        totals = {k: sum(r[k] for r in selected) for k in rows[0] if k not in heads.KEYS}
        expected.append(metrics(totals)["macro"])
    assert a["macro"]["estimate"] == pytest.approx(np.mean(expected))
    with pytest.raises(ValueError, match="Incomplete"):
        heads.source_summary(rows[1:], fits=[(11, 0), (11, 1)], reps=10)
    rows[1]["ink_tp"] -= 1
    with pytest.raises(ValueError, match="silhouette"):
        heads.source_summary(rows, fits=[(11, 0), (11, 1)], reps=10)


def test_pooling_can_hide_the_loss_of_every_crossing():
    from onestroke_model.revision.allocation_resolution import measure

    truth = np.asarray([[0.5, 0.5, 0, 0, 0, 0]] * 2)
    prediction = np.eye(6)[:2]
    s = measure(truth, {"single": prediction}, [7, 7])
    assert s["single_pixel"] == s["ceiling_pixel"] == 0.5
    assert s["single_cell"] == s["ceiling_cell"] == 1.0
    # Moving the two pixels to different signs prevents cancellation.
    t = measure(truth, {"single": prediction}, [7, 16])
    assert t["single_pixel"] == t["ceiling_cell"] == t["single_cell"] == 0.5


def test_one_label_cell_bound_is_attainable_and_sharp():
    from itertools import combinations_with_replacement

    from onestroke_model.revision.allocation_resolution import nearest_integer_histogram

    rng = np.random.default_rng(247)
    for n in range(1, 7):
        options = np.array(
            [np.bincount(x, minlength=6) for x in combinations_with_replacement(range(6), n)]
        )
        for _ in range(10):
            mass = rng.dirichlet(np.ones(6), size=n).sum(0)
            chosen = nearest_integer_histogram(mass[None])[0]
            assert chosen.sum() == n
            assert np.minimum(chosen, mass).sum() == pytest.approx(
                np.minimum(options, mass[None]).sum(1).max()
            )
    with pytest.raises(ValueError, match="total"):
        nearest_integer_histogram(np.array([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]]))


def test_pooling_does_not_reduce_common_support_intersection():
    from onestroke_model.revision.allocation_resolution import measure

    rng = np.random.default_rng(8749)
    p, q = rng.dirichlet(np.ones(6), size=(2, 100))
    labels = rng.integers(0, 18, 100)
    d = measure(p, {"method": q}, labels)
    assert d["method_pixel"] <= d["method_cell"] <= 1
    with pytest.raises(ValueError, match="unit"):
        measure(p, {"invalid": q * 2}, labels)
