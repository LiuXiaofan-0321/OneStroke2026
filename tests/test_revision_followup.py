"""Toy units only. No archived or prospective participant answers are generated."""

import numpy as np
import pytest

from onestroke_model.revision.identity import METHODS, ranking, summarize
from onestroke_model.revision.return_tables import fragment, show
from onestroke_model.revision.returns import location_block


def test_gallery_ties_and_clustering():
    assert ranking([1, 1, 0], 1) == (0.75, 0.5)
    assert ranking([2, 1, 0], 1) == (0.5, 0.0)
    with pytest.raises(ValueError):
        ranking([1], 0)
    rows = []
    for block, n in enumerate((2, 4)):
        for i in range(n):
            for j in range(n):
                ordinals = {k: float(i == j) if not block else float(i != j) for k in METHODS}
                rows.append(
                    {
                        "dyad": str(block),
                        "query": str(i),
                        "reference": str(j),
                        "query_blank": 0,
                        "reference_blank": 0,
                        **ordinals,
                    }
                )
    d = summarize(rows, reps=128)
    assert (d["dyads"], d["queries"], d["comparisons"]) == (2, 6, 20)
    # A micro average over queries would give one third. Both dyads count equally.
    assert d["statistics"]["direct_rank"]["estimate"] == 0.5
    assert d["statistics"]["direct_first"]["estimate"] == 0.5
    assert d["statistics"]["chance_first"]["estimate"] == 0.375
    assert d["statistics"]["predicted_rank - direct_rank"]["ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        summarize(rows[:-1], reps=10)
    with pytest.raises(ValueError):
        summarize(rows + [rows[0]], reps=10)


def test_empty_followup_is_not_a_result():
    no_response = {"blocks": {b: {"status": "No complete return"} for b in "ABC"}}
    assert fragment(no_response) is None
    assert show(None) == "--"
    assert show({"estimate": None}) == "--"


def test_illustrative_region_geometry_counts_abstentions_separately():
    test_ids = ("A", "B")

    def toy_pair(i):
        return "toy-" + str(i)

    inputs = [
        {"pair_id": toy_pair(i), "evaluator_id": q, "answer": [] if i < 4 else [2, 3]}
        for q in test_ids
        for i in range(40)
    ]
    book = {
        toy_pair(i): {
            "direct_cell": "1",
            "xfit_cell": "2",
            "ink_peak": "2",
            "share_peak": "2",
            "ink_extent": "1 2 3",
        }
        for i in range(40)
    }
    scores = location_block(inputs, test_ids, book, reps=16)
    assert scores["A"]["marked"] == 36
    assert scores["A"]["no_clear_difference"] == 4
    assert scores["A/B"]["both_empty"] == 4
    assert scores["A/B"]["jaccard_either_marked"]["jaccard"]["estimate"] == 1.0
    m = scores["A"]["conditional_on_marked"]
    assert m["ink_peak_hit"]["estimate"] == 1.0
    assert m["ink_peak_iou"]["estimate"] == 0.5
    assert m["ink_extent_iou"]["estimate"] == pytest.approx(2.0 / 3)
    assert m["ink_extent_exact"]["estimate"] == 0.0
    assert m["ink_extent_size"]["estimate"] == 3.0
    assert m["xfit_cell_hit - direct_cell_hit"]["estimate"] == 1.0
    with pytest.raises(ValueError):
        ranking([np.nan, 1], 0)


def test_matched_budgets_have_identical_character_sequence():
    from collections import Counter

    from onestroke_model.revision.budget_design import limited_indices

    ids = [f"{i}/{j}" for i in range(5) for j in range(12)]
    train = list(range(48))
    a = limited_indices(ids, train, 246, 1)
    b = limited_indices(ids, train, 246, 4)
    assert len(a) == len(b) == 16
    assert set(a) < set(b) <= set(train)
    assert set(Counter(a).values()) == {4}
    assert set(Counter(b).values()) == {1}
    assert [ids[k][0] for k in a] == [ids[k][0] for k in b]
    assert b == limited_indices(ids, train[::-1], 246, 4)
    with pytest.raises(ValueError):
        limited_indices(ids, train[:2], 246, 1)


def test_thresholds_are_fitted_on_other_controls_inside_resampling():
    from scipy.stats import mannwhitneyu

    from onestroke_model.revision.withholding import metrics, threshold_draws

    groups = np.repeat(np.arange(5), 3)
    control = np.array([0.0, 0.6, 0.4, 0.2, 0.3, 0.1, 0.1, 0.6, 0.9, 0.5, 0.3, 0.2, 0.5, 0.3, 0.1])
    edit = np.minimum(1.0, control + 0.2)
    freq = np.repeat([[1, 1, 1, 1, 1], [0, 1, 2, 1, 1]], 3, axis=1)
    limits = threshold_draws(control, groups, freq)
    scores = metrics(control, edit, np.ones_like(edit), np.ones_like(edit), groups, freq)
    for i, w in enumerate(freq):
        indices = np.repeat(np.arange(len(groups)), w)
        for j in range(len(groups)):
            seen = indices[groups[indices] != groups[j]]
            expected = np.quantile(control[seen], 0.95, method="inverted_cdf")
            assert limits[i, j] == expected
        stat = mannwhitneyu(edit[indices], control[indices]).statistic
        assert scores["auc"][i] == stat / len(indices) ** 2
        assert scores["sensitivity"][i] == scores["joint"][i]


def test_old_backup_reader_checks_consent_and_ignores_comments(tmp_path):
    import json

    from onestroke_model.revision.legacy_returns import ORIGINAL_VERSION, original_rows

    f = tmp_path / "toy.json"
    record = {
        "study_version": ORIGINAL_VERSION,
        "evaluator_id": "E01",
        "metadata": {"consent_confirmed": True},
        "answers": {"toy": {"rating": 2, "optional_comment": "never export this"}},
    }
    f.write_text(json.dumps(record))
    assert list(original_rows(f)) == [
        {"evaluator_id": "E01", "blinded_pair_id": "toy", "rating": 2}
    ]
    record["metadata"]["consent_confirmed"] = False
    f.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="consent"):
        list(original_rows(f))
    f.write_text(json.dumps({"study_version": "different"}))
    with pytest.raises(ValueError):
        list(original_rows(f))


def test_new_panel_keeps_legacy_version_and_avoids_linked_examples():
    from onestroke_model.revision.render_groups import group, one_per_group, retained_pairs
    from onestroke_model.revision.study import ROLES, make_pairs, samples

    v2 = make_pairs(strict=False)
    v3 = make_pairs(strict=True)
    assert v2["B"] == v3["B"]
    old = {group(r[k]) for r in v3["B"] for k in ROLES}
    new = {group(r[k]) for r in v3["A"] for k in ROLES}
    assert (len(old), len(new)) == (261, 200)
    assert not old & new
    assert len(retained_pairs(v2["A"], old)) == 82
    assert len(retained_pairs(v3["A"], old)) == 100
    assert len(retained_pairs(v2["B"])) == 117
    assert len(one_per_group([r["sample_id"] for r in samples()])) == 690
    assert {r["pair_id"] for r in v3["C"]} < {r["pair_id"] for r in v3["A"]}


def test_group_budget_cannot_reuse_a_width_variant():
    from onestroke_model.revision.budget_design import limited_indices
    from onestroke_model.revision.render_groups import group

    ids = [f"35/{j}" for j in (15, 16, 17, 18, 19, 20, 1, 2)]
    for s in range(16):
        chosen = limited_indices(ids, range(len(ids)), s, 4)
        assert len({group(ids[k]) for k in chosen}) == 4
        assert chosen[0] == limited_indices(ids, range(len(ids)), s, 1)[0]


def test_forms_cannot_be_swapped_between_studies(tmp_path):
    import json

    from onestroke_model.revision.protocol import V3_VERSION, VERSION
    from onestroke_model.revision.returns import parse_response

    path = tmp_path / "return.json"
    key = [{"blind_id": "toy", "block": "A", "evaluator_id": "R07"}]
    data = {
        "kind": "results",
        "version": V3_VERSION,
        "rater": "R07",
        "fingerprint": "test",
        "answers": {"toy": 3},
        "profile": {
            "consent": True,
            "independent": True,
            "experience": "3to9",
            "background": "specialist",
        },
    }
    path.write_text(json.dumps(data))
    assert parse_response(path, key, "test", version=V3_VERSION)[0] == "R07"
    with pytest.raises(ValueError):
        parse_response(path, key, "test", version=VERSION)
    path.write_text(json.dumps({**data, "rater": "R04"}))
    with pytest.raises(ValueError):
        parse_response(path, key, "test", version=V3_VERSION)
