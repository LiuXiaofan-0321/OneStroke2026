"""Edge cases for paired denominators and for privately supplied repeated ratings."""

import csv
import hashlib
import json
import runpy
from copy import deepcopy
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import pytest

from onestroke_model.expert_study_freeze import _evaluator_order, _make_presentations
from onestroke_model.revision import paired_diagnostics as d
from onestroke_model.revision import repeated_panel as panel
from onestroke_model.revision.allocation_summary import summarize
from onestroke_model.revision.common import SEEDS


def allocation_fixture():
    rows = []
    for i, variant, seed in product((0, 1), ("overlap", "exclusive"), SEEDS):
        base = variant == "overlap"
        # Same number of pixels per seed, unequal stratum sizes per character.
        rows.append(
            {
                "candidate": f"a{i}",
                "reference": f"b{i}",
                "char": str(i),
                "variant": variant,
                "seed": seed,
                "pixels": 20 + 10 * i,
                "crossings": i * 4,
                "shared_crossings": i * (4 if base else 2),
                "shared": 15 + i if base else 15,
                "visible": 0,
                "full": 0,
                "primary": 0,
            }
        )
    return rows


def test_stratum_contributions_sum_to_the_pooled_effect_with_paired_draws():
    cases = allocation_fixture()
    s = d.split_allocation(cases, reps=71)
    original = summarize(cases, reps=71)["contrasts"]["overlap - exclusive"]
    assert s["crossing_share"]["estimate"] == pytest.approx(4 / 50)
    assert s["overlap - exclusive crossing contribution"]["estimate"] == pytest.approx(2 / 50)
    assert s["overlap - exclusive outside contribution"]["estimate"] == pytest.approx(-1 / 50)
    for k, metric in (("overall", "pixel_agreement"), ("at crossings", "crossing_agreement")):
        p = s[f"overlap - exclusive {k}"]
        for field in ("estimate", "ci95", "valid_draws"):
            assert p[field] == pytest.approx(original[metric][field])
    assert 0 < s["overlap - exclusive at crossings"]["valid_draws"] < 71


def test_incomplete_or_changed_natural_comparisons_rejected():
    cases = allocation_fixture()
    with pytest.raises(ValueError, match="Duplicate"):
        d.split_allocation(cases + [cases[0]], reps=10)
    with pytest.raises(ValueError, match="Incomplete"):
        d.split_allocation(cases[1:], reps=10)
    cases[0]["pixels"] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        d.split_allocation(cases, reps=10)


def test_edits_join_on_ids_and_recover_corrected_and_harmed_counts():
    edits, controls = [], []
    for i in range(3):
        row = {"sample_id": str(i), "cluster": str(i), "family": 1, "empty_records": 0}
        edits.append(dict(row, frozen=i, restricted=i, completed=1 - i % 2))
        controls.append(
            dict(row, extra_svm=0, extra_local=1, extra_orientation=0, extra_attributed=int(i == 1))
        )
    result = d.compare_edits(edits, controls[::-1], reps=13)
    delta = "completed - frozen"
    assert result["correct"]["completed"] == 2
    assert result["discordant"][delta] == {"gained": 2, "lost": 1}
    assert result["accuracy"][delta]["estimate"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="Duplicate"):
        d.compare_edits(edits, [controls[1], *controls[1:]], reps=13)
    controls[2]["cluster"] = "wrong"
    with pytest.raises(ValueError, match="Unpaired"):
        d.compare_edits(edits, controls, reps=13)


def test_identical_answers_are_found_after_reordering():
    names = ("r", "s", "t")
    rows = [
        {"evaluator_id": e, "pair_id": p, "key_repeat": k, "answer": 3 + int(k and e == "r")}
        for e in names
        for p, k in (("x", 0), ("y", 0), ("x", 1))
    ]
    stats, columns = panel.response_audit(rows[::2] + rows[1::2], names)
    assert stats["pairwise_mismatches_sorted"] == [0, 1, 1]
    assert stats["distinct_response_vectors"] == len(columns) == 2
    assert stats["complete_agreement_presented_once"] == 1
    with pytest.raises(ValueError, match="Mismatched"):
        panel.response_audit(rows[:-1], names)


def test_first_encounter_is_primary_even_if_legacy_key_was_reversed(tmp_path):
    targets = {f"p{i}": {"target_char": "X", "char_id": str(i)} for i in range(60)}
    deck = _make_presentations(
        [{"pair_id": p} for p in targets], duplicate_fraction=0.3, seed=panel.PRESENTATION_SEED
    )
    name = panel.NAMES[0]
    path = tmp_path / "input.csv"
    queue = _evaluator_order(deck, name, seed=panel.PRESENTATION_SEED)
    rows = [
        {
            "presentation_order": str(i),
            "blinded_pair_id": r["blinded_pair_id"],
            "target_char": "X",
            "evaluator_id": name,
            panel.RATING: "3",
            "optional_comment": "PRIVATE",
        }
        for i, r in enumerate(queue, 1)
    ]

    def load(records):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(records)
        return panel.read_deck(path, deck, targets)

    code, fields = load(rows[::-1])
    assert code == name and "PRIVATE" not in str(fields)
    assert any(t["key_repeat"] and not t["is_repeat"] for t in fields)
    for p in targets:
        flags = [t["is_repeat"] for t in fields if t["pair_id"] == p]
        assert flags in ([0], [0, 1])
    for field, value in (
        ("target_char", "Y"),
        ("presentation_order", "2"),
        ("blinded_pair_id", "wrong"),
        (panel.RATING, "6"),
    ):
        bad = deepcopy(rows)
        bad[0][field] = value
        with pytest.raises(ValueError):
            load(bad)


def test_private_handoff_only_takes_named_cache_metadata_and_one_figure(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    root = Path(__file__).resolve().parents[1]
    driver = runpy.run_path(str(root / "paper/tools/rtx5080/experiment.py"))
    monkeypatch.chdir(tmp_path)
    Path("outputs").mkdir()
    expected = {
        "INPUTS.json",
        "SOURCE.json",
        "logs/hardware.json",
        "figures/crossing_examples.pdf",
        "figures/crossing_examples.json",
        "artifacts/revision_work/external_heads/inputs.json",
    }
    expected.update(f"artifacts/revision_work/transfer/{s}.json" for s in ("w", "project", "k"))
    expected.update(
        f"artifacts/revision_work/external_heads/{v}_{s}_{f}.json"
        for v, s, f in product(("overlap", "exclusive"), SEEDS, range(5))
    )
    extra = {
        "figures/crossing_examples.private.json",
        "figures/other.pdf",
        "artifacts/revision_work/transfer/extra.json",
        "artifacts/revision_work/external_heads/unrelated.json",
    }
    for name in expected | extra:
        p = Path(name)
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(b"fixture")
    driver["package"]()
    path = Path("outputs/OneStroke-results.zip")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == Path("outputs/SHA256.txt").read_text().split()[0]
    )
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == expected | {"CHECKSUMS.json"}
        assert set(json.loads(z.read("CHECKSUMS.json"))) == expected
