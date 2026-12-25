"""Isolated format tests with invented toy IDs and no project pairs or images."""

import json

import pytest

from onestroke_model.revision import returns
from onestroke_model.revision.protocol import V3_RATERS, V3_VERSION, digest, save_csv, save_json
from onestroke_model.revision.return_tables import fragment


def test_analyst_separates_complete_blocks_and_counts_repeats(tmp_path, monkeypatch):
    previous = tmp_path / "fixture-dev.csv"
    monkeypatch.setattr(returns, "DEV", previous)
    material = tmp_path / "key"
    key = []
    scores = []
    original = []
    paths = []
    for block, n in (("A", 100), ("B", 150)):
        for i in range(n):
            pid = f"fixture-{block}-{i}"
            scores.append(
                {
                    "pair_id": pid,
                    "char_id": f"toy-{i % 40}",
                    "asds": i,
                    "direct": i + 1,
                    "xfit": -i,
                    "production": i % 10,
                    "coverage": i % 7,
                    "direct_cell": 1,
                    "xfit_cell": 2,
                    "ink_peak": 2,
                    "share_peak": 1,
                    "ink_extent": "1 2",
                    "group_disjoint": int(block == "A" or i % 7 != 0),
                }
            )
            if block == "B":
                original.append({"source_pair_id": pid, "human_mean": i % 5 + 1})
    assert all(row["pair_id"].startswith("fixture") for row in scores)
    for rater in V3_RATERS:
        answers = {}
        for block, n, repeats in (("A", 100, 10), ("B", 150, 15), ("C", 40, 0)):
            for i in range(n + repeats):
                bid = f"test-{rater}-{block}-{i}"
                source = "A" if block == "C" else block
                key.append(
                    {
                        "evaluator_id": rater,
                        "block": block,
                        "blind_id": bid,
                        "pair_id": f"fixture-{source}-{i % n}",
                        "char_id": f"toy-{(i % n) % 40}",
                        "is_repeat": int(i >= n),
                    }
                )
                if rater == V3_RATERS[0] or (
                    rater == V3_RATERS[1] and (block == "A" or (block == "B" and i < 2))
                ):
                    answers[bid] = [1] if block == "C" else (i % n) % 5 + 1
        if not answers:
            continue
        file = tmp_path / f"fixture-{rater}.json"
        save_json(
            file,
            {
                "kind": "results",
                "version": V3_VERSION,
                "rater": rater,
                "fingerprint": "TEST-ONLY",
                "answers": answers,
                "profile": {
                    "background": "other",
                    "experience": "lt3",
                    "consent": True,
                    "independent": True,
                },
            },
        )
        paths.append(file)
    save_csv(previous, original)
    save_csv(material / "coordinator_key.csv", key)
    save_csv(material / "followup_scores.csv", scores)
    save_json(
        material / "manifest.json",
        {
            "version": V3_VERSION,
            "design_sha256": "TEST-ONLY",
            "scores_sha256": digest(material / "followup_scores.csv"),
            "key_sha256": digest(material / "coordinator_key.csv"),
        },
    )
    output = returns.analyse(paths, material, reps=16)
    a, b, c = (output["blocks"][k] for k in "ABC")
    assert (a["n_evaluators"], b["n_evaluators"]) == (2, 1)
    assert a["icc"]["icc_A1"]["estimate"] == pytest.approx(1.0)
    assert b["icc"] is None
    assert "no_shared_render_group" not in a
    assert b["no_shared_render_group"]["n"] == 128
    assert a["repeats"]["pooled"]["n"] == 20
    assert b["repeats"]["pooled"]["n"] == 15
    assert c[V3_RATERS[0]]["marked"] == 40
    assert output["returns"][V3_RATERS[1]]["missing"]["B"] == 163
    assert "original_panel_mean" not in a["mean_rating_spearman"]
    assert b["mean_rating_spearman"]["original_panel_mean"]["estimate"] == pytest.approx(1)
    assert "panel_change" not in a
    assert a["within_character"]["informative_characters"] == 0
    assert b["panel_change"]["asds"]["ci95"] == pytest.approx([0, 0])
    assert b["rating_change"]["absolute"]["estimate"] == 0
    doc = fragment(output)
    assert "2 complete returns" in doc and "1 complete return" in doc
    assert "TEST-ONLY" not in doc and all(code not in doc for code in V3_RATERS)
    assert json.dumps(output, allow_nan=False)
    assert "Change in association" in doc
    c[V3_RATERS[1]] = c[V3_RATERS[0]]
    c["/".join(V3_RATERS[:2])] = {"both_empty": 0, "jaccard_either_marked": None}
    text = fragment(output)
    assert "Reader 2, 40/40" in text and "Reader 3," not in text
    assert "1 and 2" in text and "Between-reader overlap" in text
    with pytest.raises(ValueError, match="Two exports"):
        returns.analyse([paths[0], paths[0]], material, reps=16)
