import json
from collections import Counter
from itertools import combinations

import numpy as np
import pytest
from scipy.stats import spearmanr

from onestroke_model.expert_validation import icc_2_1_and_2_k
from onestroke_model.human_validation_statistics import quadratic_weighted_kappa
from onestroke_model.revision.protocol import BLOCKS, RATERS, VERSION
from onestroke_model.revision.returns import parse_response
from onestroke_model.revision.statistics import (
    agreement,
    paired_means,
    paired_spearman,
    weighted_agreement,
    weighted_repeat,
    weighted_spearman,
    weights,
    within_character,
)
from onestroke_model.revision.study import ROLES, make_pairs, schedule


def test_cluster_frequencies_match_literal_resampling_with_ties():
    x = np.array([7.0, 1.0, 3.0, 2.0, 2.0, 4.0, 4.0])
    y = np.array([1.0, 2.0, 3.0, 3.0, 2.0, 3.0, 5.0])
    groups = np.array([1, 2, 2, 2, 3, 4, 4])
    w = np.vstack(list(weights(groups, 73, batch=15)))
    assert w.shape == (73, 7)
    assert np.all(w[:, 1] == w[:, 2])
    counts = [np.repeat(np.arange(len(x)), row.astype(int)) for row in w]
    assert len(set(map(len, counts))) > 1
    rho = [
        spearmanr(x[i], y[i]).statistic if len(set(x[i])) > 1 and len(set(y[i])) > 1 else np.nan
        for i in counts
    ]
    np.testing.assert_allclose(weighted_spearman(x, y, w), rho, atol=1e-12, equal_nan=True)
    result = paired_spearman({"x": x, "z": 2 * x}, y, groups, [("x", "z")], reps=73)
    np.testing.assert_allclose(result["x"]["ci95"], np.nanquantile(rho, [0.025, 0.975]))
    assert result["x - z"]["ci95"] == [0.0, 0.0]
    m = paired_means({"x": x}, groups, reps=73)
    np.testing.assert_allclose(
        m["x"]["ci95"], np.quantile([x[i].mean() for i in counts], [0.025, 0.975])
    )


def test_agreement_weights_equal_repeated_rows():
    matrix = np.array([[1, 2, 1], [5, 3, 4], [2, 4, 3], [1, 2, 2], [4, 5, 3]], dtype=float)
    w = np.array([[2, 1, 1, 0, 1], [1, 0, 0, 2, 3], [1, 1, 1, 1, 1]], dtype=float)
    result = weighted_agreement(matrix, w)
    qwk = weighted_repeat(matrix[:, 0], matrix[:, 1], w)["qwk"]
    for i, row in enumerate(w):
        expanded = np.repeat(matrix, row.astype(int), axis=0)
        expected = icc_2_1_and_2_k(expanded)
        assert result["icc_A1"][i] == pytest.approx(expected["icc_2_1"])
        assert result["icc_Ak"][i] == pytest.approx(expected["icc_2_k"])
        assert qwk[i] == pytest.approx(quadratic_weighted_kappa(*expanded[:, :2].T))
    assert agreement(matrix[:, :1], range(5), reps=50) is None
    constant = paired_spearman({"x": range(5)}, np.ones(5), range(5), reps=50)
    assert constant["x"] == {"estimate": None, "ci95": None, "valid_draws": 0}


def test_within_character_ties_and_equal_character_weight():
    s = within_character(
        {"x": [3, 3, 6, 2, 1, 3, 3]}, [1, 2, 3, 1, 2, 1, 1], [0, 0, 0, 1, 1, 2, 2], reps=50
    )
    assert (s["comparisons"], s["informative_characters"], s["tied_judgments"]) == (4, 2, 1)
    assert s["agreement"]["x"]["estimate"] == pytest.approx((0.5 + 1.0 + 1.0) / 3 / 2)


def test_recruitment_is_independent_and_blinded():
    cohorts = make_pairs()
    fresh, old = [{row[k] for row in cohorts[b] for k in ROLES} for b in ("A", "B")]
    assert not fresh & old and len(fresh) == 200 and len(old) == 280
    assert Counter(Counter(r["char_id"] for r in cohorts["A"]).values()) == {2: 20, 3: 20}
    assert {r["pair_id"] for r in cohorts["C"]} < {r["pair_id"] for r in cohorts["A"]}
    for b in BLOCKS:
        decks = [schedule(cohorts[b], rater, b) for rater in RATERS]
        assert len({tuple(r["pair_id"] for r in deck) for deck in decks}) == 3
        for a, c in combinations(decks, 2):
            assert not {r["blind_id"] for r in a} & {r["blind_id"] for r in c}
        for deck in decks:
            assert len(deck) == {"A": 110, "B": 165, "C": 40}[b]
            seen = {}
            for i, row in enumerate(deck):
                pid = row["pair_id"]
                if row["is_repeat"]:
                    assert i - seen[pid] >= 20
                else:
                    assert pid not in seen
                    seen[pid] = i


def test_reject_malformed_return(tmp_path):
    key = [{"evaluator_id": "R04", "blind_id": b, "block": b} for b in BLOCKS]
    item = {
        "kind": "results",
        "version": VERSION,
        "rater": "R04",
        "fingerprint": "fixture",
        "profile": {
            "consent": True,
            "independent": True,
            "background": "practitioner",
            "experience": "lt3",
        },
        "answers": {"A": 2, "B": 3, "C": [1, 2]},
    }
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(item))
    assert parse_response(path, key, "fixture")[2]["missing"] == {"A": 0, "B": 0, "C": 0}
    for other in (
        {"kind": "backup"},
        {"rater": "R05"},
        {"fingerprint": "outdated"},
        {"answers": {"A": True}},
        {"answers": {"B": 1}},
        {"answers": {"A": 5, "B": 3, "C": [1, 1]}},
        {"answers": {"A": 0}},
        {"profile": {**item["profile"], "independent": False}},
        {"answers": {"unknown": 1}},
    ):
        path.write_text(json.dumps({**item, **other}))
        with pytest.raises(ValueError):
            parse_response(path, key, "fixture")
    path.write_text('{"answers":{"A":1,"A":2}}')
    with pytest.raises(ValueError, match="Duplicate"):
        parse_response(path, key, "fixture")


def test_refitting_matches_brute_force_frequency_expansion():
    from scipy.stats import rankdata

    from onestroke_model.revision.refit import candidates, fit_fold, refit_spearman

    rng = np.random.default_rng(34)
    groups = np.repeat(np.arange(12), 3)
    features = rng.random((len(groups), 3))
    target = rng.integers(1, 6, len(groups))
    _, matrix = candidates(features)
    frequencies = next(weights(groups, 10))
    choices = fit_fold(matrix, target, groups, frequencies)
    rhos = refit_spearman(matrix[:, choices].T, target, frequencies)
    for i, w in enumerate(frequencies):
        rows = np.repeat(np.arange(len(groups)), w.astype(int))
        ranks = rankdata(matrix[rows], axis=0)
        y = rankdata(target[rows])
        cov = (y - y.mean()) @ (ranks - ranks.mean(axis=0))
        assert choices[i] == cov.argmax()
        assert rhos[i] == pytest.approx(spearmanr(matrix[rows, choices[i]], target[rows]).statistic)


def test_original_panel_does_not_impute_ratings(tmp_path):
    from onestroke_model.revision.legacy_returns import analyse, key_from_records
    from onestroke_model.revision.protocol import DEV, read_csv

    canonical, repeats = key_from_records(read_csv(DEV))
    assert len(canonical) == 150 and len(repeats) == 15
    assert set(repeats) <= set(canonical)
    assert not set(repeats.values()) & set(canonical.values())
    with pytest.raises(ValueError, match="three original returns"):
        analyse([], "E01")
    with pytest.raises(ValueError, match="non-author"):
        analyse([], None)


def test_maximum_disjoint_matches_public_count():
    from onestroke_model.revision.protocol import DEV, read_csv
    from onestroke_model.revision.scalar import disjoint_indices

    rows = [{**r, "pair_id": r["source_pair_id"]} for r in read_csv(DEV)]
    kept = disjoint_indices(rows)
    assert len(kept) == 130 and len({rows[i][k] for i in kept for k in ROLES}) == 260
