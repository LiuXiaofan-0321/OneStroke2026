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


def test_staged_recount_requires_both_test_ids_and_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from onestroke_model.revision import crossfit_eval as evaluation
    from onestroke_model.revision.protocol import save_json

    train = evaluation.train
    paths = tmp_path / "fake.pt"
    save_json(
        paths.with_suffix(".json"), {"input_sha256": "match", "loss": [0.2], "checkpoint": "weight"}
    )
    monkeypatch.setattr(evaluation, "CACHE", tmp_path)
    monkeypatch.setattr(train, "SIZE", 6)
    monkeypatch.setattr(train, "model_path", lambda *a: paths)
    monkeypatch.setattr(train, "load_model", lambda *a: None)
    monkeypatch.setattr(train, "partition", lambda *a: ([0], [1], None, None))
    ids = ["a/0", "b/0"]
    inputs = np.zeros((2, 7, 6, 6), dtype=np.uint8)
    inputs[1, 1, 1, 2] = 1
    values = np.zeros((1, 6, 6, 6), dtype=bool)
    values[0, 1, 2, 0] = True

    def write(which, mask, checkpoint="weight"):
        p = evaluation.prediction_file(which, 11, 0)
        p.parent.mkdir(exist_ok=True)
        np.savez_compressed(p, ids=["b/0"], masks=np.packbits(mask, axis=-1), checkpoint=checkpoint)

    def run():
        return evaluation.prediction_counts("overlap", 11, 0, ids, inputs, "match")

    write("overlap", values)
    write(evaluation.SINGLE, values)
    rows, meta = run()
    assert (
        len(rows) == 2 and rows[0]["ink_tp"] == rows[1]["ink_tp"] == 1 and meta["last_loss"] == 0.2
    )
    write(evaluation.SINGLE, values, checkpoint="other")
    with pytest.raises(ValueError, match="held-out fold"):
        run()
    write(evaluation.SINGLE, ~values)
    with pytest.raises(ValueError, match="projection"):
        run()


def test_published_projection_needs_only_the_two_decodings():
    subset = [r for r in _paired_counts() if r["variant"] != "exclusive"]
    d = heads.source_summary(subset, fits=[(11, 0), (11, 1)], reps=13, projection=True)
    assert set(d["variants"]) == {"overlap", heads.SINGLE}
    assert d["contrasts"]["overlap - " + heads.SINGLE]["ink"]["ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="Incomplete"):
        heads.source_summary(subset, fits=[(11, 0), (11, 1)], reps=13)


def test_explicit_cuda_request_cannot_fall_back_or_reuse_cpu_training(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from onestroke_model.revision import crossfit

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        crossfit.resolve_device("cuda")
    assert crossfit.resolve_device("cpu").type == "cpu"
    path = tmp_path / "test.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="backend"):
        crossfit.check_device(path, torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert str(crossfit.resolve_device("cuda:0")) == "cuda:0"
    with pytest.raises(ValueError, match="index"):
        crossfit.resolve_device("cuda:1")


def test_cuda_workers_partition_the_complete_paired_grid():
    pytest.importorskip("torch")
    from itertools import product

    from onestroke_model.revision import gpu_grid as grid

    pairs = set(product(grid.SEEDS, grid.FOLDS))
    for count in [1, 2, 3, 5, 15]:
        assignments = [grid.assigned(i, count) for i in range(count)]
        assert sum(map(len, assignments)) == len(pairs)
        assert {pair for batch in assignments for pair in batch} == pairs
    with pytest.raises(ValueError, match="slots"):
        grid.assigned(2, 2)
    with pytest.raises(ValueError, match="requires CUDA"):
        grid.run(0, 2, "cpu")


def test_ink_completion_only_assigns_missing_ink_and_keeps_crossings():
    from onestroke_model.revision.ink_support import decode

    ink = np.array([[1, 1, 0], [1, 0, 1]], bool)
    labels = np.zeros((2, 3, 5), bool)
    labels[0, 0, [1, 4]] = True
    labels[0, 2, 1] = True
    top = np.array([[0, 3, 2], [4, 2, 1]], np.uint8)
    result = decode(ink, labels, top)
    np.testing.assert_array_equal(result["frozen"], labels)
    np.testing.assert_array_equal(result["completed"].any(2), ink)
    assert not result["restricted"][0, 2].any()
    assert result["completed"][0, 0].tolist() == [False, True, False, False, True]
    assert result["completed"][0, 1, 3] and result["completed"][1, 0, 4]
    assert result["completed"].sum() == ink.sum() + 1
    with pytest.raises(ValueError, match="winner"):
        decode(ink, labels, top + 1)


def test_ink_support_summary_resamples_images_and_counts_both_reversals(tmp_path):
    from onestroke_model.revision.ink_support import decode, report
    from onestroke_model.revision.protocol import read_csv, save_csv

    rows, edits = [], []
    ink = np.ones((3, 3), bool)
    mask = np.zeros((3, 3, 5), bool)
    for i in range(5):
        mask[i // 3, i % 3, i] = True
    mask[1, 0, 1] = True
    incomplete = mask.copy()
    incomplete[0, 0] = False
    pred = decode(ink, incomplete, np.zeros((3, 3), np.uint8))
    for index in range(3):
        keys = {"sample_id": str(index), "cluster": str(index), "empty_records": int(index == 2)}
        for name, binary in pred.items():
            rows.append(
                {**keys, "variant": name, "seed": 9, **counts(binary, mask, endpoint=False)}
            )
        frozen = [0, 1, 2][index]
        edits.append(
            {**keys, "family": 1, "frozen": frozen, "restricted": frozen, "completed": index + 1}
        )
    d = report(rows, edits, reps=20)
    save_csv(tmp_path / "counts.csv", rows)
    save_csv(tmp_path / "edits.csv", edits)
    replay = report(read_csv(tmp_path / "counts.csv"), read_csv(tmp_path / "edits.csv"), reps=20)
    assert d == replay
    assert d["parsing"]["variants"]["frozen"]["seeds"] == ["9"]
    assert (d["gained"], d["lost"]) == (1, 1)
    assert d["accuracy"]["completed - frozen"]["estimate"] == 0
    assert d["without_empty"]["images"] == d["without_empty"]["edits"] == 2
    assert d["parsing"]["contrasts"]["completed - restricted"]["exact_overlap"]["estimate"] == 0
    with pytest.raises(ValueError, match="paired"):
        report(rows[:-1], edits, reps=4)


def test_matched_scalar_uses_the_original_human_means_and_whole_identities(monkeypatch):
    from onestroke_model.revision import head_scores as hs

    dev, base, rows = [], [], []
    for i in range(150):
        key, g = str(i), str(i // 4)
        dev.append({"source_pair_id": key, "char_id": g, "human_mean": i})
        base.append({"pair_id": key, "char_id": g, "direct": i, "direct_160": i, "xfit": i})
        rows.append({"pair_id": key, "char_id": g, **{k: i for k in hs.HEADS}})
    monkeypatch.setattr(hs, "read_csv", lambda path: dev if path == hs.DEV else base)
    report = hs.summarize(rows[::-1], reps=15)
    assert report["clusters"] == 38
    assert report["spearman"]["overlap - direct"]["ci95"] == [0, 0]
    with pytest.raises(ValueError, match="duplicated"):
        hs.summarize([rows[1], *rows[1:]], reps=10)
    with pytest.raises(ValueError, match="identity"):
        hs.summarize([{**rows[0], "char_id": "10"}, *rows[1:]], reps=10)
