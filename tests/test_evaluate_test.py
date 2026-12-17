"""The one-time expert test evaluation and the CNN command lines, end to end on the miniature dataset."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import labels
import metrics
import patch_index

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_script", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runs(tiny_data, tiny_artifacts, tmp_path_factory):
    """Cross-validation results of logistic regression and of a one-epoch CNN on the miniature dataset."""
    pytest.importorskip("torch")
    work = tmp_path_factory.mktemp("runs")
    common = ["--artifacts", str(tiny_artifacts), "--data", str(tiny_data.root), "--n-boot", "0",
              "--predictions", str(work / "predictions")]
    assert load("train_classical").main([*common, "--features-cache", str(work / "features.npy"), "--models", "logreg",
                                         "--protocol", "cv", "--out", str(work / "classical"), "--jobs", "1"]) == 0
    cnn_args = [*common, "--pixels", str(work / "pixels.npy"), "--epochs", "1", "--batch-size", "32",
                "--cap-per-image", "3", "--device", "cpu", "--out", str(work / "cnn")]
    assert load("train_cnn").main([*cnn_args, "--protocol", "cv"]) == 0
    return work, common, cnn_args


def test_cnn_command_line_saves_a_result_like_the_classical_ones(runs, tiny_artifacts, capsys):
    work, _, cnn_args = runs
    result = metrics.load_json(work / "cnn" / "cnn__cv5.json")
    assert (result["name"], result["protocol"], result["level"]) == ("cnn", "cv5", "terrain")
    assert result["fit_selection"] == {"cap_per_image": 3, "max_fit_rows": None, "feature_groups": None}
    assert result["params"]["epochs"] == 1 and result["n_features"] == 32 * 32
    assert result["footprint"]["kind"] == "CnnModel" and result["footprint"]["n_parameters"] == 241_124
    assert {"folds", "windows", "transferred", "final_threshold"} <= result.keys()
    assert (work / "predictions" / "cnn__cv5.npz").exists()
    # another setting under the same name is refused before anything is trained
    with pytest.raises(SystemExit):
        load("train_cnn").main([*cnn_args, "--protocol", "cv", "--epochs", "2"])
    capsys.readouterr()
    with pytest.raises(SystemExit):  # also when its result would go elsewhere: the stored predictions are one file
        load("train_cnn").main([*cnn_args[:-2], "--out", str(work / "elsewhere"), "--protocol", "cv", "--epochs", "2"])
    assert "held-out predictions of a run with other settings (params)" in capsys.readouterr().err
    assert not (work / "elsewhere").exists()
    capsys.readouterr()
    assert load("train_cnn").main([*cnn_args, "--protocol", "split"]) == 0
    split = metrics.load_json(work / "cnn" / "cnn__split.json")
    assert split["eval"]["n"] > 0
    # the start-up line counts the capped rows of the training split, the pool this protocol fits on
    assert f"| {sum(split['counts']['fit'].values()):,} rows of train to fit on" in capsys.readouterr().out


def test_test_sets_are_scored_once_with_the_threshold_of_the_cross_validation(runs, tiny_artifacts, capsys):
    work, common, _ = runs
    out = work / "test"
    args = [*common[:4], "--features-cache", str(work / "features.npy"), "--pixels", str(work / "pixels.npy"),
            "--runs", str(work / "classical" / "logreg__cv5.json"), str(work / "cnn" / "cnn__cv5.json"),
            "--out", str(out), "--n-boot", "0", "--jobs", "1", "--device", "cpu"]
    script = load("evaluate_test")
    assert script.main(args) == 0
    index = patch_index.load_index(tiny_artifacts)[0]
    for name in ("logreg", "cnn"):
        record = metrics.load_json(out / f"{name}__test.json")
        cv = metrics.load_json(work / ("classical" if name == "logreg" else "cnn") / f"{name}__cv5.json")
        assert record["protocol"] == "test" and record["repeated"] is False
        assert set(record["sources"]) == {"curiosity", "mer"}
        for source, split in (("curiosity", "test"), ("mer", "test_mer")):
            scored, rows = record["sources"][source], index[index["split"] == split]
            assert scored["n"] == len(rows) and scored["threshold"] == cv["final_threshold"]
            assert scored["support"] == labels.tier_counts(rows["label"].to_numpy())
            assert scored["hazard"]["n"] == int((rows["label"] == labels.HAZARD).sum())
            assert 0 <= scored["hazard"]["caught_at_threshold"] <= scored["hazard"]["n"]
            assert np.array(scored["confusion_default"]).sum() == len(rows)
            assert scored["accuracy_default"] == pytest.approx(np.trace(scored["confusion_default"]) / len(rows))
        # the scores of every test patch are kept, so a later question needs no second look at the test sets:
        # what the result reports can be counted again from them
        kept = np.load(out / f"{name}__test.npz")
        assert float(kept["threshold"]) == cv["final_threshold"]
        for source, split in (("curiosity", "test"), ("mer", "test_mer")):
            scored, positions = record["sources"][source], kept[f"{source}_positions"]
            proba = kept[f"{source}_tier_proba"]
            assert proba.dtype == np.float64 and proba.shape == (scored["n"], len(labels.TIERS))
            assert (index["split"].to_numpy()[positions] == split).all()
            y = index["label"].to_numpy()[positions]
            flagged = proba[:, labels.HAZARD] >= cv["final_threshold"]
            assert int((flagged & (y == labels.HAZARD)).sum()) == scored["hazard"]["caught_at_threshold"]
            assert flagged.mean() == pytest.approx(scored["flagged_share_at_threshold"])
            assert (proba.argmax(axis=1) == y).mean() == pytest.approx(scored["accuracy_default"])
        assert record["evaluated_at"].startswith(record["evaluated_on"])
    assert metrics.load_json(out / "logreg__test.json")["fit_history"] is None
    history = metrics.load_json(out / "cnn__test.json")["fit_history"]  # the one fit that could go wrong unseen
    assert [epoch["epoch"] for epoch in history] == [1] and all(epoch["loss"] > 0 for epoch in history)
    dev = index["split"].isin(["train", "val"]).sum()
    assert metrics.load_json(out / "logreg__test.json")["n_fit"] == dev          # every training and validation patch
    assert metrics.load_json(out / "cnn__test.json")["n_fit"] < dev              # capped, as in its cross-validation

    # looked at once: a second run is refused, and a forced one says that it is a repeat
    before = (out / "logreg__test.json").read_bytes()
    capsys.readouterr()
    with pytest.raises(SystemExit):
        script.main(args)
    assert "already evaluated" in capsys.readouterr().err and (out / "logreg__test.json").read_bytes() == before
    assert script.main([*args, "--overwrite"]) == 0
    assert all(json.loads((out / f"{name}__test.json").read_text())["repeated"] is True for name in ("logreg", "cnn"))


def test_a_run_that_stopped_halfway_is_finished_without_scoring_anything_twice(runs, capsys):
    work, common, _ = runs
    out = work / "test_partial"
    shared = [*common[:4], "--features-cache", str(work / "features.npy"), "--pixels", str(work / "pixels.npy"),
              "--out", str(out), "--n-boot", "0", "--jobs", "1", "--device", "cpu"]
    logreg, network = str(work / "classical" / "logreg__cv5.json"), str(work / "cnn" / "cnn__cv5.json")
    script = load("evaluate_test")
    assert script.main([*shared, "--runs", logreg]) == 0      # as if the CNN step had failed after this one
    before = (out / "logreg__test.json").read_bytes()
    capsys.readouterr()
    assert script.main([*shared, "--runs", logreg, network]) == 0
    assert "left as they are: logreg" in capsys.readouterr().out
    assert (out / "logreg__test.json").read_bytes() == before
    assert json.loads((out / "cnn__test.json").read_text())["repeated"] is False


def test_only_a_main_cross_validation_result_can_be_evaluated_on_the_test_sets(runs, tmp_path, capsys):
    work, common, _ = runs
    shared = [*common[:4], "--features-cache", str(work / "features.npy"), "--pixels", str(work / "pixels.npy"),
              "--out", str(tmp_path / "test"), "--n-boot", "0", "--jobs", "1", "--device", "cpu"]
    script = load("evaluate_test")
    reference = json.loads((work / "classical" / "logreg__cv5.json").read_text())
    cases = {"does not exist": None,
             "not a cross-validation result": json.loads((work / "cnn" / "cnn__split.json").read_text()),
             "sample of the rows": {**reference, "fit_selection": {**reference["fit_selection"], "max_fit_rows": 100}},
             "subset of the features": {**reference, "fit_selection": {**reference["fit_selection"],
                                                                       "feature_groups": ["moments"]}},
             "no model named": {**reference, "name": "svm"},
             "tagged variant": {**reference, "name": "logreg-cap20"}}
    for message, content in cases.items():
        path = tmp_path / "candidate.json"
        path.unlink(missing_ok=True)
        if content is not None:
            path.write_text(json.dumps(content))
        capsys.readouterr()
        with pytest.raises(SystemExit):  # refused before the valid first model is fitted or anything is written
            script.main([*shared, "--runs", str(work / "classical" / "logreg__cv5.json"), str(path)])
        assert message in capsys.readouterr().err, message
        assert not (tmp_path / "test").exists()


def test_cnn_benchmark_writes_its_cost_and_keeps_the_other_rows(runs, tiny_data, tiny_artifacts, tmp_path):
    work, _, _ = runs
    csv = tmp_path / "recall_vs_compute.csv"
    csv.write_text("model,recall_at_10,latency_ms,size_bytes\nlogreg,0.7,80.0,1024\ncnn,0.1,1.0,1\n")
    args = ["--artifacts", str(tiny_artifacts), "--data", str(tiny_data.root), "--run", str(work / "cnn" / "cnn__cv5.json"),
            "--frames", "2", "--patches-per-frame", "4", "--repeats", "1", "--out", str(tmp_path / "compute"),
            "--csv", str(csv)]
    script = load("benchmark_cnn")
    with pytest.raises(SystemExit):  # a frame of 1,024 of these small patches is more than the miniature split holds
        script.main([a for a in args if a not in ("--patches-per-frame", "4")])
    assert script.main(args) == 0
    assert metrics.load_json(tmp_path / "compute" / "cnn.json")["patches_per_frame"] == 4
    measured = metrics.load_json(tmp_path / "compute" / "cnn.json")
    assert measured["n_parameters"] == 241_124 and measured["size_bytes"] == 4 * measured["n_stored_numbers"]
    assert measured["n_stored_numbers"] >= measured["n_parameters"]  # batch normalization also stores running statistics
    assert measured["threads"] == 1 and measured["latency_ms_per_frame"] > 0 and measured["macs_per_patch"] > 0
    assert "torch" in measured["machine"] and not {"user", "hostname", "node"} & measured["machine"].keys()
    cv = metrics.load_json(work / "cnn" / "cnn__cv5.json")
    at_ten = next(b["recall"] for b in cv["eval"]["budgets"] if abs(b["alert_rate"] - 0.10) < 1e-9)
    assert measured["recall_at_10"] == pytest.approx(at_ten)
    rows = csv.read_text().strip().splitlines()
    assert rows[1] == "logreg,0.7,80.0,1024" and len(rows) == 3       # the other model's row, untouched
    written = dict(zip(rows[0].split(","), rows[2].split(",")))          # the stale cnn row is replaced by the measurement
    assert written["model"] == "cnn" and int(written["size_bytes"]) == measured["size_bytes"]
    assert float(written["latency_ms"]) == pytest.approx(measured["latency_ms_per_frame"])
    assert float(written["recall_at_10"]) == pytest.approx(at_ten)


def test_cnn_hazard_rule_grid_caps_under_each_rule(runs, tiny_data, tiny_artifacts, tmp_path):
    args = ["--artifacts", str(tiny_artifacts), "--data", str(tiny_data.root), "--pixels", str(runs[0] / "pixels.npy"),
            "--protocol", "split", "--epochs", "1", "--batch-size", "32", "--cap-per-image", "3", "--device", "cpu",
            "--n-boot", "0", "--out", str(tmp_path / "sensitivity")]
    script = load("run_cnn_sensitivity")
    assert script.main(args) == 0
    grid = metrics.load_json(tmp_path / "sensitivity" / "cnn__sensitivity.json")
    assert grid["name"] == "cnn" and grid["thresholds"] == list(labels.SENSITIVITY_THRESHOLDS)
    assert len(grid["cells"]) == len(grid["thresholds"]) ** 2
    assert grid["fit_selection"] == {"cap_per_image": 3, "max_fit_rows": None} and grid["params"]["epochs"] == 1
    with pytest.raises(SystemExit):  # other settings under the same name are refused before anything is trained
        script.main([*args, "--epochs", "2"])
