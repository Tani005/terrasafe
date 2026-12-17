import importlib.util
import sys
import types
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

import figures
import metrics
from labels import HAZARD, TERRAIN, TIERS

SKILL = {"logreg": 1.8, "rf": 2.4, "cnn": 3.0}  # how well each synthetic model separates the classes
THRESHOLDS = [0.1, 0.2, 0.3]
REAL_COUNTS = {
    "train": {"patches": 468097, "images": 12852, "safe": 162496, "caution": 299823, "hazard": 5778},
    "val": {"patches": 123112, "images": 3212, "safe": 55872, "caution": 66547, "hazard": 693},
    "test": {"patches": 7162, "images": 322, "safe": 3770, "caution": 3385, "hazard": 7},
    "test_mer": {"patches": 3458, "images": 204, "safe": 1473, "caution": 1948, "hazard": 37},
}
TEST_SET_OPTIONS = pd.DataFrame({
    "source": ["Curiosity"] * 3 + ["MER"] * 3,
    "variant": ["min1", "min2", "min3"] * 2,
    "hazard_patches": [30, 12, 7, 98, 48, 37],
})


def problem(seed, n=3000, skill=2.0, hazard=0.05, n_classes=3, model=0):
    """Synthetic labels, probabilities that favor the true class, and an image id per sample.

    ``seed`` fixes the labels and ``model`` the noise in the probabilities, so
    several models can be scored on the same patches, as in the project.
    """
    rest = np.full(n_classes - 1, (1 - hazard) / (n_classes - 1))
    y = np.random.default_rng(seed).choice(n_classes, size=n, p=[*rest, hazard])
    logits = np.random.default_rng([seed, model]).normal(size=(n, n_classes))
    logits[np.arange(n), y] += skill
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return y, proba, np.arange(n) // 12


def from_disk(result, folder, name="result"):
    """A result as the figures usually meet it: saved by ``metrics.save_json`` and loaded back, NaN as null."""
    return metrics.load_json(metrics.save_json(result, Path(folder) / f"{name}.json"))


def drawn_texts(fig):
    """The text objects a figure actually draws: titles, axis and tick labels in view, notes and legends."""
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        yield from ax.texts
        if ax.get_legend() is not None:
            yield from ax.get_legend().get_texts()
        if not ax.axison:
            continue
        yield from (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label)
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            yield from (tick.label1 for tick in axis.get_major_ticks() if low <= tick.get_loc() <= high)
    for legend in fig.legends:
        yield from legend.get_texts()
    yield from fig.texts


def text_outside_canvas(fig) -> list[str]:
    """Texts of a figure that reach past the edge of its canvas, where they would be cut off in the saved file."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    outside = []
    for text in drawn_texts(fig):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -1 or box.y0 < -1 or box.x1 > width + 1 or box.y1 > height + 1:
            outside.append(text.get_text())
    return outside


def saved(fig, tmp_path, name):
    """Save through ``save_figure`` and check the two files, that no text is cut off and that the figure is closed."""
    assert isinstance(fig, Figure)
    assert text_outside_canvas(fig) == []
    pdf, png = figures.save_figure(fig, tmp_path / name)
    assert (pdf.name, png.name) == (f"{name}.pdf", f"{name}.png")
    assert pdf.read_bytes().startswith(b"%PDF") and pdf.stat().st_size > 5_000
    assert png.read_bytes().startswith(b"\x89PNG") and png.stat().st_size > 5_000
    assert plt.get_fignums() == []
    return pdf, png


def drawn(fig):
    """Render a figure without writing it, to prove a variant draws; returns its axes' texts."""
    assert isinstance(fig, Figure)
    fig.canvas.draw()
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    plt.close(fig)
    return texts


def markers(ax):
    return [line for line in ax.lines if line.get_marker() not in ("None", "", None)]


def bars(fig):
    return [patch for ax in fig.axes for patch in ax.patches if isinstance(patch, figures._Bar)]


@pytest.fixture(autouse=True)
def no_figure_left_open():
    yield
    left = plt.get_fignums()
    plt.close("all")
    assert left == [], "a figure was left open"


@pytest.fixture(scope="module")
def evals(tmp_path_factory):
    """``metrics.evaluate`` results of three synthetic models, read back from disk."""
    folder = tmp_path_factory.mktemp("evals")
    out = {}
    for k, (name, skill) in enumerate(SKILL.items()):
        y, proba, groups = problem(0, skill=skill, model=k)
        out[name] = from_disk(metrics.evaluate(y, proba, groups=groups, n_boot=20), folder, name)
    return out


def split_result(name, evaluation, seed=0):
    """A ``classical.run_split`` result built by hand from the contract, around a real evaluation."""
    y, proba, _ = problem(seed, n_classes=4)
    return {
        "name": name, "protocol": "split", "level": "terrain", "hazard_threshold": 0.2, "params": {}, "n_features": 46,
        "footprint": {"kind": name, "pickle_bytes": 1000}, "fit_seconds": 1.0, "predict_seconds": 0.1,
        "predict_ms_per_1k": 0.03, "counts": {"fit": {}, "eval": {}}, "eval": evaluation,
        "eval_strict": {**evaluation, "n_dropped": 0},
        "eval_terrain": metrics.evaluate(y, proba, class_names=TERRAIN, n_boot=0),
    }


def cv_result(name, skill, *, seed=1, n_folds=5, target=0.95, n_boot=30):
    """A ``classical.run_cv`` result built by hand from its documented form, with the metrics computed for real.

    The groups of the synthetic problem stand in for time windows. Each fold is
    decided at the threshold that reaches the target on the other folds.
    """
    y, proba, groups = problem(seed, n=4000, skill=skill, model=list(SKILL).index(name))
    fold = groups % n_folds
    is_hazard, flagged, records = y == HAZARD, np.zeros(len(y), dtype=bool), []
    for k in range(n_folds):
        others, scored_rows = fold != k, fold == k
        threshold = metrics.threshold_for_recall(is_hazard[others], proba[others, -1], target)["threshold"]
        scored = metrics.evaluate(y[scored_rows], proba[scored_rows], target_recalls=(target,), threshold=threshold,
                                  n_boot=0)
        flagged[scored_rows] = proba[scored_rows, -1] >= threshold
        records.append({
            "fold": k, "n_fit": int(others.sum()), "n_eval": int(scored_rows.sum()),
            "n_hazard_eval": int(is_hazard[scored_rows].sum()), "hazard_share": float(is_hazard[scored_rows].mean()),
            "threshold": threshold, "auprc": scored["hazard_curve"]["auprc"], "macro_f1": scored["argmax"]["macro_f1"],
            "hazard_recall": scored["argmax"]["hazard_recall"], "hazard_precision": scored["argmax"]["hazard_precision"],
            "tuned": {key: scored["tuned"][0][key] for key in ("recall", "precision", "alert_rate", "threshold")},
            "transferred": {key: scored["transferred"][key] for key in ("recall", "precision", "alert_rate", "missed")},
        })
    decisions = np.where(flagged, HAZARD, proba[:, :-1].argmax(axis=1))
    caught = int((is_hazard & flagged).sum())
    ci = {}
    if n_boot:
        spread = metrics.bootstrap_decisions(y, decisions, groups, n_boot=n_boot)
        ci = {"recall": spread["hazard_recall"], "precision": spread["hazard_precision"],
              "alert_rate": spread["alert_rate"]}
    transferred = {"recall": caught / int(is_hazard.sum()), "precision": caught / int(flagged.sum()),
                   "alert_rate": float(flagged.mean()), "missed": int(is_hazard.sum()) - caught,
                   "summary": metrics.summarize(metrics.confusion_matrix(y, decisions)), "ci": ci}
    windows = []
    for window in np.unique(groups):
        here = groups == window
        n_hazard = int(is_hazard[here].sum())
        windows.append({"window": int(window), "fold": int(fold[here][0]), "n": int(here.sum()), "n_hazard": n_hazard,
                        "flagged_share": float(flagged[here].mean()),
                        "recall": float((is_hazard & flagged)[here].sum() / n_hazard) if n_hazard else float("nan"),
                        "missed": int((is_hazard & ~flagged)[here].sum())})
    return {
        "name": name, "protocol": f"cv{n_folds}", "level": "tier", "hazard_threshold": 0.2, "target_recall": target,
        "params": {}, "n_features": 46, "footprint": {"kind": name, "pickle_bytes": 1000}, "fit_seconds": 5.0,
        "predict_seconds": 0.5, "predict_ms_per_1k": 0.03, "counts": {"fit": {}, "eval": {}},
        "eval": metrics.evaluate(y, proba, groups=groups, target_recalls=(target,), n_boot=20),
        "folds": records, "transferred": transferred, "windows": windows,
    }


def sensitivity_result(name, skill, *, seed=2, thresholds=THRESHOLDS, reference=0.2):
    """A ``sensitivity.run_sensitivity`` result built by hand from the contract: one evaluation per cell."""
    cells = []
    for i, a in enumerate(thresholds):
        for j, b in enumerate(thresholds):  # a stricter rule leaves fewer hazard patches to score
            y, proba, groups = problem(seed + j, skill=skill - 2 * abs(a - b), hazard=0.012 / b,
                                       model=10 * list(SKILL).index(name) + i)
            scored = metrics.evaluate(y, proba, groups=groups, target_recalls=(0.95,), n_boot=0)
            if a != b:
                for key in ("precision", "recall", "thresholds"):
                    del scored["hazard_curve"][key]
            cells.append({"train_threshold": a, "eval_threshold": b, "eval": scored})
    return {"name": name, "level": "terrain", "thresholds": list(thresholds), "reference": reference,
            "target_recall": 0.95, "label_shift": [], "cells": cells}


@pytest.fixture(scope="module")
def cv_results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cv")
    return [from_disk(cv_result(name, skill), folder, name) for name, skill in SKILL.items()]


@pytest.fixture(scope="module")
def sensitivity_results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sensitivity")
    return [from_disk(sensitivity_result(name, skill), folder, name) for name, skill in SKILL.items()]


def test_style_backend_and_fixed_colors():
    assert matplotlib.get_backend().lower() == "agg"
    plt.rcParams.update({"font.size": 20, "pdf.fonttype": 3})
    figures.use_style()
    assert plt.rcParams["font.size"] == 8 and plt.rcParams["pdf.fonttype"] == 42 and plt.rcParams["savefig.dpi"] == 300
    assert tuple(figures.TIER_COLORS) == tuple(figures.TIER_MARKERS) == TIERS
    assert set(figures.MODEL_COLORS) == set(figures.MODEL_MARKERS) == set(figures.MODEL_LABELS) == set(SKILL)
    colors = [*figures.TIER_COLORS.values(), *figures.MODEL_COLORS.values()]
    assert len(set(colors)) == 6  # no color means both a tier and a model


def test_a_model_keeps_its_color_and_other_series_get_spare_ones():
    styles = figures._series_styles(["rf", "cnn", "logreg"])
    for name, style in styles.items():
        assert (style.color, style.marker, style.label) == (
            figures.MODEL_COLORS[name], figures.MODEL_MARKERS[name], figures.MODEL_LABELS[name])
    styles = figures._series_styles(["rf", "rf_cap20", "Small-CNN", "baseline"])
    assert styles["rf"].color == figures.MODEL_COLORS["rf"] and styles["Small-CNN"].color == figures.MODEL_COLORS["cnn"]
    assert styles["rf_cap20"].label == "rf_cap20" and styles["baseline"].label == "baseline"
    assert len({(s.color, s.marker) for s in styles.values()}) == 4
    assert not {styles["rf_cap20"].color, styles["baseline"].color} & set(figures.MODEL_COLORS.values())
    with pytest.raises(ValueError, match="too many"):
        figures._series_styles([f"series{k}" for k in range(6)])


def test_save_figure_makes_folders_keeps_dots_in_the_name_and_repeats_exactly(tmp_path):
    cm = [[50, 4, 1], [6, 40, 2], [1, 2, 9]]
    pdf, png = saved(figures.plot_confusion(cm, TIERS), tmp_path / "new" / "folder", "confusion.v2")
    assert pdf.parent == tmp_path / "new" / "folder"
    again, _ = saved(figures.plot_confusion(cm, TIERS), tmp_path, "again")
    assert again.read_bytes() == pdf.read_bytes()  # no timestamp inside: same input, same file


def test_class_balance(tmp_path):
    fig = figures.plot_class_balance(REAL_COUNTS)
    ax = fig.axes[0]
    assert ax.get_xscale() == "log" and len(markers(ax)) == 12
    texts = [t.get_text() for t in ax.texts]
    assert {"5,778 (1.2%)", "693 (0.6%)", "7 (0.1%)", "37 (1.1%)"} <= set(texts)  # hazard: count and share
    assert {"Validation", "Test (MER)", "468,097 patches"} <= set(texts)
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["Safe", "Caution", "Hazard"]
    lowest, highest = ax.get_xlim()
    assert lowest < 7 and highest > 299823
    saved(fig, tmp_path, "class_balance")

    # a split without hazard patches still gets its label, and a tier with no patch has no marker
    fig = figures.plot_class_balance({"train": {"safe": 40, "caution": 55, "hazard": 0},
                                      "extra": {"safe": 0, "caution": 9, "hazard": 3}})
    assert len(markers(fig.axes[0])) == 4
    assert {"0 (0.0%)", "3 (25.0%)", "extra"} <= set(drawn(fig))
    for bad in ({}, {"train": {"safe": 0, "caution": 0, "hazard": 0}}):
        with pytest.raises(ValueError):
            figures.plot_class_balance(bad)


def test_split_timeline(tiny_index, tmp_path):
    index, images, _ = tiny_index
    fig = figures.plot_split_timeline(images, index)
    ax = fig.axes[0]
    timed = index[index["window"] >= 0]
    hazard = timed[timed["label"] == HAZARD].groupby("window").size()
    val_windows = images.loc[images["split"] == "val", "window"].nunique()
    assert len(bars(fig)) == len(hazard) > 0  # one bar per window that has hazard patches
    assert len(ax.patches) - len(bars(fig)) == val_windows > 0  # one shaded band per validation window
    assert f"{hazard.max():,}" in [t.get_text() for t in ax.texts]
    assert ax.get_ylim()[0] == 0 and ax.get_ylim()[1] > hazard.max()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [f"Validation window ({val_windows} of 10)"]
    saved(fig, tmp_path, "split_timeline")

    with pytest.raises(ValueError, match="time window"):
        figures.plot_split_timeline(images[images["split"] == "test"], index)
    no_hazard = index.assign(label=0)
    assert not bars(fig := figures.plot_split_timeline(images, no_hazard))
    drawn(fig)


def test_confusion(evals, tmp_path):
    cm = evals["rf"]["argmax"]["confusion"]
    fig = figures.plot_confusion(cm, TIERS, title="Random forest")
    ax = fig.axes[0]
    texts = [t.get_text() for t in ax.texts]
    assert len(texts) == 18  # a share and a count in each cell
    assert f"{cm[2][2] / sum(cm[2]):.1%}" in texts and f"{cm[0][0]:,}" in texts
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Safe", "Caution", "Hazard"]
    assert ax.get_title(loc="left") == "Random forest"
    assert ax.get_ylim()[0] > ax.get_ylim()[1]  # the first class is the top row
    saved(fig, tmp_path, "confusion")

    y, proba, _ = problem(3, n_classes=4)
    terrain = metrics.evaluate(y, proba, class_names=TERRAIN, n_boot=0)["argmax"]["confusion"]
    texts = drawn(figures.plot_confusion(terrain, TERRAIN, normalize=False))
    assert texts == [f"{count:,}" for row in terrain for count in row]

    # a rare error is not rounded down to zero, and a class without true examples has no share
    texts = drawn(figures.plot_confusion([[99999, 1, 0], [0, 0, 0], [0, 5, 5]], TIERS))
    assert "<0.1%" in texts and texts.count("n/a") == 3 and "50.0%" in texts
    with pytest.raises(ValueError, match="3x3"):
        figures.plot_confusion(np.ones((4, 4)), TIERS)


def test_hazard_pr(evals, tmp_path):
    fig = figures.plot_hazard_pr(evals)
    ax = fig.axes[0]
    curves = [line for line in ax.lines if len(line.get_xdata()) > 2]
    assert [line.get_color() for line in curves] == [figures.MODEL_COLORS[name] for name in evals]
    for name, curve, point in zip(evals, curves, markers(ax)):
        assert list(curve.get_xdata()) == evals[name]["hazard_curve"]["recall"]
        tuned = evals[name]["tuned"][0]
        assert (point.get_xdata()[0], point.get_ydata()[0]) == (tuned["recall"], tuned["precision"])
        assert point.get_marker() == figures.MODEL_MARKERS[name]
    prevalence = evals["rf"]["hazard_curve"]["prevalence"]
    assert ax.get_legend() is None  # the legend sits outside the axes, where it cannot hide a curve
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [
        *(f"{figures.MODEL_LABELS[name]} (AUPRC {evals[name]['hazard_curve']['auprc']:.2f})" for name in evals),
        f"hazard prevalence {prevalence:.2%} (random flags)"]
    assert [t.get_text() for t in ax.texts] == ["target recall 95%"]
    assert any(list(line.get_ydata()) == [prevalence, prevalence] for line in ax.lines)
    # precision is on a log axis that starts at a round value just under the prevalence (about 5% here)
    assert ax.get_yscale() == "log" and ax.get_xlim() == (0, 1) and ax.get_ylim() == (0.02, 1)
    saved(fig, tmp_path, "hazard_pr")

    with pytest.raises(ValueError, match="target recall 0.9"):
        figures.plot_hazard_pr(evals, target_recall=0.9)
    with pytest.raises(ValueError, match="empty"):
        figures.plot_hazard_pr({})


def test_hazard_pr_leaves_out_a_model_without_hazard_patches(evals, tmp_path):
    y = np.array([0, 1] * 30)
    proba = np.tile([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1]], (30, 1))
    empty = from_disk(metrics.evaluate(y, proba, n_boot=0), tmp_path)
    assert empty["hazard_curve"]["auprc"] is None  # how a NaN comes back from disk
    fig = figures.plot_hazard_pr({"rf": evals["rf"], "cnn": empty})
    assert [t.get_text() for t in fig.legends[0].get_texts()][:-1] == [
        f"Random forest (AUPRC {evals['rf']['hazard_curve']['auprc']:.2f})"]
    drawn(fig)
    with pytest.raises(ValueError, match="no evaluation holds a hazard patch"):
        figures.plot_hazard_pr({"cnn": empty})


def test_threshold_sensitivity(sensitivity_results, tmp_path):
    fig = figures.plot_threshold_sensitivity(sensitivity_results)
    panels = [ax for ax in fig.axes if ax.axison]
    assert [ax.get_title(loc="left") for ax in panels] == ["AUPRC", "Recall at 10% flagged", "Flagged for 95% recall"]
    grid = {(c["train_threshold"], c["eval_threshold"]): c["eval"] for c in sensitivity_results[1]["cells"]}
    for ax in panels:
        assert len(ax.lines) == 6  # per model: trained at the same threshold, and trained at the reference
        assert [t.get_text() for t in ax.get_xticklabels()] == ["10%", "20%", "30%"]
        assert ax.get_ylim()[0] == 0
    reference_line, matched_line = panels[0].lines[2:4]  # the second model
    assert list(matched_line.get_ydata()) == [grid[t, t]["hazard_curve"]["auprc"] for t in THRESHOLDS]
    assert list(reference_line.get_ydata()) == [grid[0.2, t]["hazard_curve"]["auprc"] for t in THRESHOLDS]
    assert matched_line.get_color() == reference_line.get_color() == figures.MODEL_COLORS["rf"]
    key = next(ax for ax in fig.axes if not ax.axison)
    assert [t.get_text() for t in key.get_legend().get_texts()] == [
        "Logistic regression", "Random forest", "CNN", "trained at that threshold", "trained at 20%"]
    counts = ", ".join(f"{grid[t, t]['support']['hazard']:,}" for t in THRESHOLDS)
    assert key.texts[0].get_text() == f"Hazard patches scored\nat 10%, 20%, 30%:\n{counts}"
    saved(fig, tmp_path, "threshold_sensitivity")


def test_threshold_sensitivity_variants(sensitivity_results):
    # a reference threshold that is not on the grid leaves only the lines trained at each threshold
    off_grid = [{**result, "reference": 0.25} for result in sensitivity_results[:2]]
    fig = figures.plot_threshold_sensitivity(off_grid)
    assert all(len(ax.lines) == 2 for ax in fig.axes if ax.axison)
    assert len(next(ax for ax in fig.axes if not ax.axison).get_legend().get_texts()) == 3
    drawn(fig)
    # models scored on different patches cannot share one line of hazard counts
    fig = figures.plot_threshold_sensitivity([sensitivity_results[0], sensitivity_result("rf", 2.4, seed=9)])
    assert not next(ax for ax in fig.axes if not ax.axison).texts
    drawn(fig)
    other_grid = sensitivity_result("rf", 2.0, thresholds=[0.2, 0.4])
    with pytest.raises(ValueError, match="different threshold grids"):
        figures.plot_threshold_sensitivity([sensitivity_results[0], other_grid])
    with pytest.raises(ValueError, match="empty"):
        figures.plot_threshold_sensitivity([])


def test_fold_variability(cv_results, tmp_path):
    fig = figures.plot_fold_variability(cv_results)
    recall_axis, precision_axis = fig.axes
    for ax, key in ((recall_axis, "recall"), (precision_axis, "precision")):
        points = markers(ax)
        assert len(points) == 6  # per model: the five folds, then all folds pooled
        for result, per_fold, pooled in zip(cv_results, points[0::2], points[1::2]):
            assert list(per_fold.get_ydata()) == [record["transferred"][key] for record in result["folds"]]
            assert list(pooled.get_ydata()) == [result["transferred"][key]]
            assert per_fold.get_color() == figures.MODEL_COLORS[result["name"]]
        intervals = [line for line in ax.lines if line.get_marker() == "None" and len(set(line.get_xdata())) == 1]
        assert [list(line.get_ydata()) for line in intervals[: len(cv_results)]] == [
            result["transferred"]["ci"][key] for result in cv_results]
    assert any(list(line.get_ydata()) == [0.95, 0.95] for line in recall_axis.lines)  # the target
    assert "dashed: the target recall, 95%" in [t.get_text() for t in recall_axis.texts]
    assert 1.0 < recall_axis.get_ylim()[1] < 1.02 and precision_axis.get_ylim()[0] == 0
    n_hazard = [record["n_hazard_eval"] for record in cv_results[0]["folds"]]
    assert [t.get_text() for t in precision_axis.get_xticklabels()] == [
        *(f"{k}\n{n:,}" for k, n in enumerate(n_hazard)), f"all\n{sum(n_hazard):,}"]
    saved(fig, tmp_path, "fold_variability")


def test_fold_variability_variants(tmp_path):
    # the target is read from the result when it is recorded there; without a bootstrap there is no interval
    result = cv_result("rf", 2.4, n_folds=4, target=0.9, n_boot=0)
    assert "recall" not in result["transferred"]["ci"]
    fig = figures.plot_fold_variability([from_disk(result, tmp_path)])
    assert "dashed: the target recall, 90%" in [t.get_text() for t in fig.axes[0].texts]
    assert len(markers(fig.axes[0])) == 2 and len(fig.axes[0].lines) == 4  # markers, target line, divider
    drawn(fig)
    # models scored on different patches: the fold labels carry no hazard counts
    fig = figures.plot_fold_variability([cv_result("logreg", 1.8), cv_result("rf", 2.4, seed=5)])
    assert [t.get_text() for t in fig.axes[1].get_xticklabels()] == ["0", "1", "2", "3", "4", "all"]
    assert fig.axes[1].get_xlabel() == "Evaluation fold"
    drawn(fig)
    with pytest.raises(ValueError, match="empty"):
        figures.plot_fold_variability([])


def test_window_recall(cv_results, tmp_path):
    fig = figures.plot_window_recall(cv_results, min_hazard=2)
    recall_axis, share_axis = fig.axes
    for result, recall_points, share_points in zip(cv_results, markers(recall_axis), markers(share_axis)):
        rich = [w for w in result["windows"] if w["n_hazard"] >= 2]
        assert 0 < len(rich) and list(recall_points.get_ydata()) == [w["recall"] for w in rich]
        assert list(share_points.get_ydata()) == [w["flagged_share"] for w in result["windows"]]
        assert recall_points.get_color() == share_points.get_color() == figures.MODEL_COLORS[result["name"]]
        worst = min(rich, key=lambda w: w["recall"])
        assert f"window {worst['window']}: {worst['recall']:.0%}" in [t.get_text() for t in recall_axis.texts]
    assert any(list(line.get_ydata()) == [0.95, 0.95] for line in recall_axis.lines)  # the target
    assert share_axis.get_ylim()[0] == 0 and "at least 2 hazard patches" in share_axis.get_xlabel()
    assert len(fig.legends) == 1 and len(fig.legends[0].get_texts()) == len(cv_results)
    saved(fig, tmp_path, "window_recall")

    # one model needs no legend; a window below the hazard minimum gets no recall marker
    alone = figures.plot_window_recall(cv_results[:1], min_hazard=10**6)
    assert alone.legends == [] and markers(alone.axes[0]) == [] and len(markers(alone.axes[1])) == 1
    drawn(alone)
    with pytest.raises(ValueError, match="empty"):
        figures.plot_window_recall([])


def test_test_set_options(tmp_path):
    fig = figures.plot_test_set_options(TEST_SET_OPTIONS)
    ax = fig.axes[0]
    assert len(bars(fig)) == 6
    texts = [t.get_text() for t in ax.texts]
    assert {"30 + 98 = 128", "12 + 48 = 60", "7 + 37 = 44", "target: 500 per class"} <= set(texts)
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["Curiosity", "MER"]
    assert [t.get_text() for t in ax.get_yticklabels()][2] == "min3 (3 of 3 experts)"
    assert ax.get_xlim()[0] == 0 and ax.get_xlim()[1] > 500
    saved(fig, tmp_path, "test_set_options")

    # one source needs no legend, a variant with no hazard patch no bar, and the axis grows past the target
    one = pd.DataFrame({"variant": ["a", "b"], "source": ["Curiosity"] * 2, "hazard_patches": [0, 900]})
    fig = figures.plot_test_set_options(one, target=100)
    assert len(bars(fig)) == 1 and not fig.legends and fig.axes[0].get_xlim()[1] > 900
    assert {"0", "900", "target: 100 per class"} <= set(drawn(fig))
    with pytest.raises(ValueError, match="hazard_patches"):
        figures.plot_test_set_options(TEST_SET_OPTIONS.rename(columns={"hazard_patches": "n"}))
    with pytest.raises(ValueError, match="no rows"):
        figures.plot_test_set_options(TEST_SET_OPTIONS.iloc[:0])


def test_recall_vs_compute(tmp_path):
    rows = pd.DataFrame({"model": ["logreg", "rf", "cnn"], "recall_at_10": [0.62, 0.74, 0.91],
                         "latency_ms": [1.9, 2.6, 14.0], "size_bytes": [1.1e3, 4.8e7, 3.9e5]})
    fig = figures.plot_recall_vs_compute(rows)
    latency, size = fig.axes
    # latencies lie within one order of magnitude and start at zero; sizes span many and are on a log axis
    assert (latency.get_xscale(), size.get_xscale()) == ("linear", "log")
    assert latency.get_xlim() == (0.0, 15.0) and list(latency.get_xticks()) == [0.0, 5.0, 10.0, 15.0]
    for ax, column in ((latency, "latency_ms"), (size, "size_bytes")):
        points = markers(ax)
        assert [p.get_color() for p in points] == [figures.MODEL_COLORS[m] for m in rows["model"]]
        assert [p.get_xdata()[0] for p in points] == rows[column].tolist()
        assert [p.get_ydata()[0] for p in points] == rows["recall_at_10"].tolist()
        assert ax.get_xlim()[0] < rows[column].min() and ax.get_xlim()[1] > rows[column].max()
    assert latency.get_ylim() == (0.6, 1.0)
    assert latency.get_ylabel() == "Hazard recall at 10% flagged"
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["Logistic regression", "Random forest", "CNN"]
    saved(fig, tmp_path, "recall_vs_compute")

    with pytest.raises(ValueError, match="positive"):
        figures.plot_recall_vs_compute(rows.assign(latency_ms=[0.0, 1.0, 2.0]))


def test_recall_vs_compute_shows_variants_in_their_model_color(tmp_path):
    rows = pd.DataFrame({"model": ["logreg", "logreg-no-gradient", "logreg-fast", "rf", "rf-compact", "ours"],
                         "recall_at_10": [0.71, 0.70, 0.67, 0.74, 0.72, 0.80],
                         "latency_ms": [86.0, 41.0, 12.0, 98.0, 88.0, 30.0],
                         "size_bytes": [1024, 928, 688, 2.2e8, 4.1e6, 5e5]})
    fig = figures.plot_recall_vs_compute(rows)
    points = markers(fig.axes[0])
    purple, green = figures.MODEL_COLORS["logreg"], figures.MODEL_COLORS["rf"]
    assert [p.get_color() for p in points[:5]] == [purple, purple, purple, green, green]
    assert points[5].get_color() not in (purple, green)  # a name outside the three families takes a spare color
    assert len({p.get_marker() for p in points[:3]}) == 3 and points[3].get_marker() != points[4].get_marker()
    assert points[0].get_marker() == figures.MODEL_MARKERS["logreg"] and points[3].get_marker() == figures.MODEL_MARKERS["rf"]
    # a model is filled and on top; its variants are open outlines underneath, so a variant cannot hide its model
    assert [p.get_markerfacecolor() == "none" for p in points[:5]] == [False, True, True, False, True]
    assert points[0].get_zorder() > points[1].get_zorder() and points[3].get_zorder() > points[4].get_zorder()

    # the order of the rows does not matter: timing one model again moves its row to the end of the file
    shuffled = figures.plot_recall_vs_compute(rows.iloc[[2, 4, 5, 1, 3, 0]])
    again = markers(shuffled.axes[0])
    assert [(p.get_marker(), p.get_color(), p.get_xdata()[0]) for p in again] == [
        (p.get_marker(), p.get_color(), p.get_xdata()[0]) for p in points]
    assert [t.get_text() for t in shuffled.legends[0].get_texts()] == [t.get_text() for t in fig.legends[0].get_texts()]
    drawn(shuffled)
    figures.plt.close(shuffled)
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [
        "Logistic regression", "\u2026 without gradient features", "\u2026 fast features only", "Random forest",
        "Compact forest", "ours"]
    assert fig.axes[0].get_ylim() == (0.6, 0.9)
    assert fig.axes[0].get_xlim() == (0.0, 100.0)  # models that take 86, 88 and 98 ms are apart on a linear axis
    on_a_tick = figures.plot_recall_vs_compute(rows.assign(latency_ms=rows["latency_ms"] * 100 / 98))  # slowest: 100 ms
    assert on_a_tick.axes[0].get_xlim()[1] > 100  # the axis goes one tick further, so no model sits on the frame
    figures.plt.close(on_a_tick)
    saved(fig, tmp_path, "recall_vs_compute_variants")
    with pytest.raises(ValueError, match="size_bytes"):
        figures.plot_recall_vs_compute(rows.drop(columns="size_bytes"))
    with pytest.raises(ValueError, match="no models"):
        figures.plot_recall_vs_compute(rows.iloc[:0])


@pytest.fixture
def patch_store_calls(monkeypatch):
    """Stand-in for ``patch_store`` that records what the gallery asks for and returns noise."""
    calls = []

    def load_patches(index, data_root=None, *, patch_size=128, n_jobs=None):
        calls.append({"index": index, "data_root": data_root, "patch_size": patch_size, "n_jobs": n_jobs})
        return np.random.default_rng(0).integers(0, 256, size=(len(index), patch_size, patch_size), dtype=np.uint8)

    monkeypatch.setitem(sys.modules, "patch_store", types.SimpleNamespace(load_patches=load_patches))
    return calls


def test_patch_gallery_picks_patches_per_tier(patch_store_calls, tmp_path):
    images = [f"safe{k % 10}" for k in range(30)] + [f"caution{k % 3}" for k in range(30)] + ["rock_a"] * 4 + ["rock_b"]
    index = pd.DataFrame({"label": [0] * 30 + [1] * 30 + [2] * 5, "image_id": images})
    fig = figures.plot_patch_gallery(index, "somewhere", per_tier=4, seed=1, patch_size=16)
    call = patch_store_calls[-1]
    asked = call["index"]
    assert (call["data_root"], call["patch_size"], call["n_jobs"]) == ("somewhere", 16, 1)
    assert asked["label"].tolist() == [0] * 4 + [1] * 4 + [2] * 4  # one row of four per tier, in tier order
    assert asked["image_id"].iloc[:4].nunique() == 4  # different images while the tier has them
    assert asked["image_id"].iloc[4:7].nunique() == 3 and set(asked["image_id"].iloc[8:10]) == {"rock_a", "rock_b"}
    assert sum(len(ax.images) for ax in fig.axes) == 12 and len(fig.axes) == 12
    assert [t.get_text() for ax in fig.axes for t in ax.texts] == ["Safe", "Caution", "Hazard"]
    saved(fig, tmp_path, "patch_gallery")

    figures.plot_patch_gallery(index, per_tier=4, seed=1, patch_size=16)
    assert patch_store_calls[-1]["index"].index.tolist() == asked.index.tolist()  # the seed fixes the choice
    figures.plot_patch_gallery(index, per_tier=4, seed=2, patch_size=16)
    assert patch_store_calls[-1]["index"].index.tolist() != asked.index.tolist()
    plt.close("all")

    # a tier with too few patches leaves the rest of its row empty; the default size spans both columns
    fig = figures.plot_patch_gallery(index[index["label"] != 1], patch_size=8)
    assert patch_store_calls[-1]["index"]["label"].tolist() == [0] * 6 + [2] * 5
    assert [len(ax.images) for ax in fig.axes] == [1] * 6 + [0] * 6 + [1] * 5 + [0]
    assert fig.get_size_inches()[0] == figures.DOUBLE_COLUMN
    drawn(fig)
    with pytest.raises(ValueError, match="per_tier"):
        figures.plot_patch_gallery(index, per_tier=0)
    with pytest.raises(ValueError, match="no patches"):
        figures.plot_patch_gallery(index.iloc[:0])


def test_patch_gallery_shows_the_stored_pixels(tiny_data, tiny_index, tmp_path):
    patch_store = pytest.importorskip("patch_store")
    index = tiny_index[0]
    train = index[index["split"] == "train"]
    fig = figures.plot_patch_gallery(train, tiny_data.root, per_tier=3, patch_size=32)
    shown = [ax.images[0].get_array() for ax in fig.axes if ax.images]
    assert len(shown) == 9 and all(tile.shape == (32, 32) for tile in shown)
    pixels = patch_store.load_patches(train, tiny_data.root, patch_size=32, n_jobs=1)
    assert all((pixels == tile).all(axis=(1, 2)).any() for tile in shown)  # each tile is a patch of the split, unchanged
    assert fig.get_size_inches()[0] == figures.SINGLE_COLUMN
    drawn(fig)


def test_figures_draw_the_results_of_the_real_modules(tiny_index, tmp_path):
    """Guards the schemas: results of ``classical`` and ``sensitivity`` as they are today, read back from disk."""
    classical = pytest.importorskip("classical")
    sensitivity = pytest.importorskip("sensitivity")
    from threadpoolctl import threadpool_limits  # comes with scikit-learn, which the two modules need anyway

    index = tiny_index[0]
    counts = index[["n_soil", "n_bedrock", "n_sand", "n_big_rock"]].to_numpy(dtype=np.float64)
    noise = np.random.default_rng(0).normal(0, 0.3, counts.shape)
    X = (counts / counts.sum(axis=1, keepdims=True) + noise).astype(np.float32)
    run = {"name": "logreg", "n_boot": 10}
    with threadpool_limits(limits=1):  # the matrices are tiny; one thread is quicker on a busy machine
        split = from_disk(classical.run_split(classical.make_logreg, X, index, **run), tmp_path, "split")
        cv = from_disk(classical.run_cv(classical.make_logreg, X, index, **run), tmp_path, "cv")
        grid = from_disk(sensitivity.run_sensitivity(
            sensitivity.sklearn_fit_predict(classical.make_logreg, X, 4), index, name="logreg"), tmp_path, "grid")

    for fig in (
        figures.plot_hazard_pr({"logreg": split["eval"]}, target_recall=split["target_recall"]),
        figures.plot_hazard_pr({"logreg": cv["eval"]}),
        figures.plot_confusion(split["eval"]["argmax"]["confusion"], split["eval"]["classes"]),
        figures.plot_confusion(split["eval_terrain"]["argmax"]["confusion"], split["eval_terrain"]["classes"]),
        figures.plot_fold_variability([cv]),
        figures.plot_window_recall([cv], min_hazard=1),
        figures.plot_threshold_sensitivity([grid]),
    ):
        assert isinstance(fig, Figure)  # every key the figure reads was there
        plt.close(fig)


def load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def recorded_saves(monkeypatch):
    """Stand-in for ``save_figure`` that notes the figure's name and closes it, without rendering anything."""
    names = []

    def save_figure(fig, path_stem):
        assert isinstance(fig, Figure)
        names.append(Path(path_stem).name)
        plt.close(fig)
        return [Path(f"{path_stem}.pdf"), Path(f"{path_stem}.png")]

    monkeypatch.setattr(figures, "save_figure", save_figure)
    return names


def test_cli_writes_the_dataset_figures_and_notes_what_it_skips(tiny_data, tiny_artifacts, tmp_path, capsys):
    results, out = tmp_path / "results", tmp_path / "figures"
    (results / "audit").mkdir(parents=True)
    TEST_SET_OPTIONS.rename(columns={"hazard_patches": "hazard_patches_at_0.20"}).assign(images=300).to_csv(
        results / "audit" / "test_set_options.csv", index=False)  # as scripts/audit_dataset.py writes it
    (results / "audit" / "label_rule.json").write_text('{"patches": 3}')  # another script's file, not a result
    (results / "notes.json").write_text("not json")

    status = load_script().main(["--artifacts", str(tiny_artifacts), "--results", str(results),
                                 "--data", str(tiny_data.root), "--out", str(out)])
    printed = capsys.readouterr().out
    assert status == 0 and "FAILED" not in printed
    expected = {"class_balance", "split_timeline", "test_set_options"}
    if importlib.util.find_spec("patch_store"):
        expected.add("patch_gallery")
    else:
        assert "skip   patch_gallery" in printed
    assert {p.stem for p in out.glob("*.pdf")} == {p.stem for p in out.glob("*.png")} == expected
    assert all(p.stat().st_size > 5_000 for p in out.iterdir())
    skipped = [line.split()[1].rstrip(":") for line in printed.splitlines() if line.startswith("skip")]
    assert skipped[-6:] == ["hazard_pr", "confusion", "fold_variability", "window_recall", "threshold_sensitivity",
                            "recall_vs_compute"]
    assert "recall_vs_compute.csv (columns: model, recall_at_10, latency_ms, size_bytes)" in printed
    assert printed.splitlines()[-1].startswith(f"{len(expected)} figures written to")


def test_cli_builds_the_figures_of_every_result_it_finds(evals, cv_results, sensitivity_results, recorded_saves,
                                                         tmp_path, capsys):
    results = tmp_path / "results"
    logreg = split_result("logreg", evals["logreg"])
    del logreg["eval_terrain"]  # as when a model predicts the tiers directly
    metrics.save_json(logreg, results / "classical" / "logreg__split.json")
    metrics.save_json(split_result("rf", evals["rf"]), results / "classical" / "rf__split.json")
    metrics.save_json(cv_results[1], results / "classical" / "rf__cv5.json")
    metrics.save_json(cv_results[2], results / "cnn" / "cnn__cv5.json")  # found by content, wherever it is saved
    metrics.save_json(split_result("rf", evals["cnn"]), results / "an_older_run" / "rf__split.json")  # a second rf
    metrics.save_json(split_result("rf-compact", evals["cnn"]), results / "ablations" / "rf-compact__split.json")
    # a variant of the hyperparameter study is not a fourth model of the figures
    metrics.save_json(dict(cv_results[1], name="rf-leaf50"), results / "hyperparameters" / "rf-leaf50__cv5.json")
    metrics.save_json(sensitivity_results[1], results / "sensitivity" / "rf__sensitivity.json")
    pd.DataFrame({"model": ["rf"], "recall_at_10": [0.8], "latency_ms": [2.0], "size_bytes": [5e6]}).to_csv(
        results / "recall_vs_compute.csv", index=False)

    status = load_script().main(["--artifacts", str(tmp_path / "none"), "--results", str(results),
                                 "--out", str(tmp_path / "figures")])
    printed = capsys.readouterr().out
    assert status == 0 and "FAILED" not in printed
    assert recorded_saves == [
        "hazard_pr_split", "confusion_logreg_split", "confusion_rf_split", "confusion_terrain_rf_split",
        "hazard_pr_cv5", "confusion_rf_cv5", "confusion_cnn_cv5", "fold_variability_cv5", "window_recall_cv5",
        "threshold_sensitivity", "recall_vs_compute"]
    skipped = [line.split()[1].rstrip(":") for line in printed.splitlines() if line.startswith("skip")]
    assert skipped == ["class_balance", "split_timeline", "patch_gallery", "test_set_options"]
    notes = [line for line in printed.splitlines() if line.startswith("note")]
    assert len(notes) == 1 and "classical/rf__split.json is used instead of" in notes[0] and "rf (split)" in notes[0]


def test_cli_notes_each_figure_it_skips(tmp_path, capsys):
    out = tmp_path / "figures"
    status = load_script().main(["--artifacts", str(tmp_path / "none"), "--results", str(tmp_path / "none"),
                                 "--out", str(out)])
    lines = capsys.readouterr().out.splitlines()
    assert status == 0 and not out.exists()
    assert [line.split()[1].rstrip(":") for line in lines[:-1]] == [
        "class_balance", "split_timeline", "patch_gallery", "test_set_options", "hazard_pr", "confusion",
        "fold_variability", "window_recall", "threshold_sensitivity", "recall_vs_compute"]
    assert all(line.startswith("skip") for line in lines[:-1]) and lines[-1].startswith("0 figures written")


def test_cli_reports_a_broken_input_and_builds_the_rest(evals, recorded_saves, tmp_path, capsys):
    results = tmp_path / "results"
    (results / "audit").mkdir(parents=True)
    pd.DataFrame({"variant": ["min3"], "source": ["MER"]}).to_csv(results / "audit" / "test_set_options.csv", index=False)
    broken = split_result("rf", evals["rf"])
    broken["eval"] = {**broken["eval"], "tuned": []}  # no operating point to mark on the curve
    metrics.save_json(broken, results / "classical" / "rf__split.json")
    status = load_script().main(["--artifacts", str(tmp_path / "none"), "--results", str(results),
                                 "--out", str(tmp_path / "figures")])
    printed = capsys.readouterr().out
    assert status == 1
    assert "FAILED test_set_options: ValueError: options is missing the columns ['hazard_patches']" in printed
    assert "FAILED hazard_pr_split: ValueError: no operating point was tuned for target recall 0.95" in printed
    assert recorded_saves == ["confusion_rf_split", "confusion_terrain_rf_split"]  # the figures after the failures
    assert "skip   fold_variability: no cross-validation results" in printed
    assert printed.splitlines()[-1].endswith("2 failed") and plt.get_fignums() == []


def test_rates_are_written_as_percent_like_the_text_of_the_report(cv_results, evals):
    """The report writes recall and flagged shares in percent; an axis in fractions would make the reader convert."""
    def tick_labels(axis):
        return [tick.get_text() for tick in axis.get_ticklabels() if tick.get_text()]

    windows = figures.plot_window_recall(cv_results, min_hazard=2)
    folds = figures.plot_fold_variability(cv_results)
    curves = figures.plot_hazard_pr(evals)
    for fig in (windows, folds, curves):
        fig.canvas.draw()
    rate_axes = [ax.yaxis for ax in windows.axes] + [ax.yaxis for ax in folds.axes] + [
        curves.axes[0].xaxis, curves.axes[0].yaxis]
    for axis in rate_axes:
        labels = tick_labels(axis)
        assert labels and all(label.endswith("%") for label in labels), labels
    assert figures._percent(0.95) == "95%" and figures._percent(0.005) == "0.5%"
    for fig in (windows, folds, curves):
        plt.close(fig)


def test_window_recall_writes_one_note_for_models_that_share_their_weakest_window(cv_results):
    """Two notes at nearly the same height would print over each other; one note carries both values."""
    import copy

    shared = copy.deepcopy(cv_results[:2])
    for result, low in zip(shared, (0.31, 0.33)):
        for window in result["windows"]:
            window["n_hazard"] = max(window["n_hazard"], 5)
            window["recall"] = max(window["recall"] or 0.0, 0.5)
        result["windows"][3]["recall"] = low
    fig = figures.plot_window_recall(shared, min_hazard=2)
    notes = [t.get_text() for t in fig.axes[0].texts if t.get_text().startswith("window")]
    assert notes == [f"window {shared[0]['windows'][3]['window']}: 31% (logistic regression), 33% (random forest)"]
    drawn(fig)
    figures.plt.close(fig)


def test_hazard_pr_draws_operating_points_that_cannot_hide_each_other(evals):
    fig = figures.plot_hazard_pr(evals)
    points = markers(fig.axes[0])
    assert len(points) == len(evals) and all(p.get_markerfacecolor() == "none" for p in points)
    assert [p.get_markeredgecolor() for p in points] == [p.get_color() for p in points]  # an outline in the model's color
    sizes = [p.get_markersize() for p in points]
    assert sizes == sorted(sizes, reverse=True) and len(set(sizes)) == len(sizes)  # nested outlines when they coincide
    drawn(fig)
    figures.plt.close(fig)


def test_cli_keeps_going_past_inputs_it_cannot_use(evals, cv_results, sensitivity_results, recorded_saves,
                                                   tmp_path, capsys):
    results = tmp_path / "results"
    metrics.save_json(cv_results[0], results / "classical" / "logreg__cv5.json")
    metrics.save_json(cv_results[1], results / "classical" / "rf__cv5.json")
    by_hand = {key: value for key, value in cv_results[2].items() if key not in ("folds", "windows", "transferred")}
    metrics.save_json(by_hand, results / "cnn" / "cnn__cv5.json")           # a result without per-fold records
    (results / "classical" / "cut_off__cv5.json").write_text('{"name": "rf", "protocol": "cv5", "eval": {')
    metrics.save_json(sensitivity_results[0], results / "sensitivity" / "logreg__sensitivity.json")
    metrics.save_json({**sensitivity_results[1], "name": "rf-quick"}, results / "sensitivity" / "rf-quick__sensitivity.json")
    damaged = tmp_path / "patch_dataset"
    damaged.mkdir()
    (damaged / "manifest.json").write_text("{}")                             # a manifest without its index

    status = load_script().main(["--artifacts", str(damaged), "--results", str(results), "--out", str(tmp_path / "figures")])
    printed = capsys.readouterr().out
    # the damaged dataset costs its own three figures and nothing else
    failed = [line.split()[1].rstrip(":") for line in printed.splitlines() if line.startswith("FAILED")]
    assert status == 1 and failed == ["class_balance", "split_timeline", "patch_gallery"]
    assert "cannot load the patch dataset" in printed
    assert recorded_saves == ["hazard_pr_cv5", "confusion_logreg_cv5", "confusion_rf_cv5", "confusion_cnn_cv5",
                              "fold_variability_cv5", "window_recall_cv5", "threshold_sensitivity"]
    notes = [line for line in printed.splitlines() if line.startswith("note")]
    assert any("cut_off__cv5.json is not valid JSON" in note for note in notes)
    assert any("cnn (cv5) has no per-fold results and is left out" in note for note in notes)


def test_cli_leaves_tagged_sensitivity_grids_out_of_the_figure(sensitivity_results, tmp_path, monkeypatch, capsys):
    results = tmp_path / "results"
    metrics.save_json(sensitivity_results[0], results / "sensitivity" / "logreg__sensitivity.json")
    metrics.save_json({**sensitivity_results[1], "name": "rf-quick"}, results / "sensitivity" / "rf-quick__sensitivity.json")
    script = load_script()
    _, grids = script.load_results(results)
    assert [grid["name"] for grid in grids] == ["logreg"]
    (results / "sensitivity" / "logreg__sensitivity.json").unlink()
    assert [grid["name"] for grid in script.load_results(results)[1]] == ["rf-quick"]  # all there is, so it is shown
