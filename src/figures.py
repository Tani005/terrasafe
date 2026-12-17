"""Figures for the TerraSafe report, drawn in one visual system.

Every figure in the report comes from a function in this module, so the same
thing looks the same wherever it appears:

* Hue means identity and nothing else. The three risk tiers have fixed colors
  (safe blue, caution yellow, hazard red) and so have the three models
  (logistic regression violet, random forest green, CNN magenta). The two sets
  share no color, so a color learned in one figure holds in the next.
* Quantity is position or length, or a neutral gray ramp in the confusion
  matrix. It is never a second hue.
* A dashed line is a reference value (a target, a baseline), never data.

Both color sets were checked for red-green color blindness before use: every
pair within a set, on a white surface, with protanopia and deuteranopia
simulated (Machado et al. 2009) and the difference measured as OKLab distance
x 100. The closest two tier colors are 19.8 apart and the closest two model
colors 17.6, where 8 is the usual target. Tiers and models also differ in
marker shape, and every series is named in a legend or a label, so no figure
relies on color alone.

Figures are sized for a two-column paper: 3.4 in (one column) or 7.0 in (both
columns) wide, with 7 to 8 pt text at that size; the confusion matrix is
narrower so that three fit side by side. ``save_figure`` writes a vector PDF
and a 300 dpi PNG. Plot functions return the figure and never show it.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import NamedTuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path as OutlinePath
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, MultipleLocator, NullFormatter, NullLocator
from matplotlib.transforms import IdentityTransform

from labels import HAZARD, TIERS

# Scripts write figures to files, on machines that may have no display. In a notebook the inline backend
# is left alone, so that a figure returned here shows under its cell and the reader's own plots keep working.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

SINGLE_COLUMN = 3.4  # figure widths in inches
DOUBLE_COLUMN = 7.0

SURFACE = "#ffffff"
INK = "#0b0b0b"  # values and names
INK_SECONDARY = "#52514e"  # axis labels, tick labels, notes
INK_MUTED = "#898781"  # reference lines
AXIS = "#c3c2b7"
GRID = "#e1e0d9"
REFERENCE_DASH = (0, (4, 2.5))

TIER_COLORS = {"safe": "#5598e7", "caution": "#eda100", "hazard": "#d03b3b"}
TIER_MARKERS = {"safe": "o", "caution": "s", "hazard": "D"}
MODEL_COLORS = {"logreg": "#6250d6", "rf": "#008300", "cnn": "#e87ba4"}
MODEL_MARKERS = {"logreg": "o", "rf": "s", "cnn": "^"}
MODEL_LABELS = {"logreg": "Logistic regression", "rf": "Random forest", "cnn": "CNN"}
# Legend names of model variants; a variant not listed here is shown under its own name.
MODEL_VARIANT_LABELS = {"rf-compact": "Compact forest", "logreg-no-gradient": "… without gradient features",
                        "logreg-fast": "… fast features only"}
# Markers for further variants of a model family within one figure; the family keeps its color.
_VARIANT_MARKERS = ("D", "v", "P", "X", "*")
# Names under which a model family may appear in a result's name.
_MODEL_ALIASES = {"logreg": {"logreg", "logistic", "lr"}, "rf": {"rf", "forest"}, "cnn": {"cnn", "convnet"}}
# For a series that is none of the three models. The first color passes the same check next to the model
# colors (16.2); the later ones come too close to an earlier color, so there the marker has to tell them apart.
_EXTRA_STYLES = (("#eda100", "D"), ("#e34948", "v"), ("#1baf7a", "P"), ("#2a78d6", "X"), ("#eb6834", "*"))

SPLIT_LABELS = {"train": "Train", "val": "Validation", "test": "Test (Curiosity)", "test_mer": "Test (MER)"}
VARIANT_LABELS = {"min1": "min1 (≥1 of 3 experts)", "min2": "min2 (≥2 of 3 experts)", "min3": "min3 (3 of 3 experts)"}

# Pale to dark gray in even lightness steps, for the one place where shade means quantity. It starts
# just off the surface color, so an empty cell of the confusion matrix still shows as a cell.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "terrasafe_gray", [(0.0, "#f0efec"), (0.088, GRID), (0.27, AXIS), (0.636, INK_MUTED), (1.0, INK_SECONDARY)]
)

_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7.5,
    "text.color": INK,
    "axes.titlecolor": INK,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "lines.linewidth": 1.5,
    "lines.markersize": 6.5,
    "lines.markeredgecolor": SURFACE,  # a ring in the surface color keeps overlapping markers apart
    "lines.markeredgewidth": 0.9,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.4,
    "legend.borderaxespad": 0.2,
    "legend.borderpad": 0.3,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,  # embed text as TrueType, not as outlines
    "ps.fonttype": 42,
}


def use_style() -> None:
    """Set the shared matplotlib style: print-sized sans-serif text, hairline axes and grid, thin marks."""
    plt.rcParams.update(_STYLE)


def save_figure(fig, path_stem) -> list[Path]:
    """Write ``<path_stem>.pdf`` (vector) and ``<path_stem>.png`` (300 dpi), then close the figure."""
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_name(stem.name + suffix) for suffix in (".pdf", ".png")]
    fig.savefig(paths[0], metadata={"CreationDate": None})  # no timestamp, so equal input gives an equal file
    fig.savefig(paths[1], dpi=300)
    plt.close(fig)
    return paths


def _figure(width: float, height: float, nrows: int = 1, ncols: int = 1, **kwargs):
    """A new figure in the shared style, with its axes; sizes are in inches."""
    use_style()
    return plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", **kwargs)


def _num(value) -> float:
    """A number from a result dict; None (how ``metrics.save_json`` stores NaN) becomes NaN again."""
    return math.nan if value is None else float(value)


def _compact(value: float, _position=None) -> str:
    """Tick label with an SI suffix: 1500 -> '1.5k', 2000000 -> '2M'."""
    for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= scale:
            return f"{value / scale:g}{suffix}"
    return f"{value:g}"


def _percent(value: float, _position=None) -> str:
    """A rate as the text and the tables of the report write it: 0.95 is 95%."""
    return f"{100 * value:g}%"


def _bytes(value: float, _position=None) -> str:
    for scale, unit in ((1e9, "GB"), (1e6, "MB"), (1e3, "kB")):
        if value >= scale:
            return f"{value / scale:g} {unit}"
    return f"{value:g} B"


def _luminance(color) -> float:
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _ink_on(color) -> str:
    """White or near-black text, whichever stands out more on a fill of this color."""
    return SURFACE if _luminance(color) < 0.18 else INK


def _tint(color, strength: float) -> tuple[float, float, float]:
    """``color`` mixed with the surface color; strength 1 is the color itself."""
    return tuple(strength * c + (1 - strength) * s for c, s in zip(to_rgb(color), to_rgb(SURFACE)))


def _title_case(name: str) -> str:
    return str(name).replace("_", " ").capitalize()


def _tuned_point(evaluation: dict, target_recall: float) -> dict:
    """The operating point ``metrics.evaluate`` tuned for one target recall."""
    for point in evaluation["tuned"]:
        if math.isclose(point["target_recall"], target_recall):
            return point
    have = ", ".join(f"{p['target_recall']:g}" for p in evaluation["tuned"]) or "none"
    raise ValueError(f"no operating point was tuned for target recall {target_recall:g} (the evaluation has: {have})")


def _unit_floor(values) -> float:
    """Lower axis limit for a rate that lives near 1: a multiple of 0.1 below the smallest value, 0.8 at most."""
    finite = [v for v in values if math.isfinite(v)]
    return min(0.8, max(0.0, math.floor((min(finite) - 0.02) * 10) / 10)) if finite else 0.0


def _rate_top(values) -> float:
    """Upper limit of a rate axis that starts at 0: the whole unit range, or just above the data when all is small."""
    largest = max((v for v in values if math.isfinite(v)), default=1.0)
    return 1.05 if largest > 0.6 else max(largest * 1.2, 0.01)


class _Series(NamedTuple):
    color: str
    marker: str
    label: str
    filled: bool = True  # False: an open marker, for a variant drawn next to its model


def _model_family(name: str) -> str | None:
    words = set(re.split(r"[^a-z0-9]+", str(name).lower()))
    return next((family for family, aliases in _MODEL_ALIASES.items() if words & aliases), None)


def _series_styles(names) -> dict[str, _Series]:
    """Color, marker and legend label for each series of one figure.

    A model keeps its color in every figure. A name that belongs to none of the
    three models, or to one already drawn in this figure, takes the next of
    five spare colors.
    """
    styles, drawn, extras = {}, set(), iter(_EXTRA_STYLES)
    for name in names:
        family = _model_family(name)
        if family is not None and family not in drawn:
            drawn.add(family)
            color, marker = MODEL_COLORS[family], MODEL_MARKERS[family]
        else:
            try:
                color, marker = next(extras)
            except StopIteration:
                raise ValueError(
                    f"{len(list(names))} series are too many to tell apart in one figure; split them over several"
                ) from None
        key = str(name).lower()
        styles[name] = _Series(color, marker, MODEL_LABELS.get(key) or MODEL_VARIANT_LABELS.get(key) or str(name))
    return styles


def _variant_order(names) -> list:
    """``names`` with each model followed by its variants: families in their fixed order, then everything else.

    Within a family the model itself comes first, then the variants that have a
    label of their own in the order of ``MODEL_VARIANT_LABELS``, then the rest
    by name. The order of the input does not matter, so a figure looks the same
    whichever model was measured last.
    """
    families, known = list(MODEL_COLORS), list(MODEL_VARIANT_LABELS)

    def key(item):
        position, name = item
        lower, family = str(name).lower(), _model_family(name)
        if family is None:
            return len(families), 0, position, ""
        rank = 0 if lower == family else 1 + known.index(lower) if lower in known else 1 + len(known)
        return families.index(family), rank, 0, lower

    return [name for _, name in sorted(enumerate(names), key=key)]


def _variant_styles(names) -> dict[str, _Series]:
    """Styles for a figure that shows variants of the same model side by side, in ``_variant_order``.

    Unlike ``_series_styles``, every variant keeps the color of its model family.
    The model itself has the family's filled marker; each variant has an open
    marker of another shape. So "which model" reads from the color, "which
    variant" from the shape, and a variant that lands on top of its model does
    not hide it.
    """
    styles, variants, extras = {}, {}, iter(_EXTRA_STYLES)
    for name in _variant_order(list(names)):
        key, family = str(name).lower(), _model_family(name)
        label = MODEL_LABELS.get(key) or MODEL_VARIANT_LABELS.get(key) or str(name)
        if family is None:
            try:
                color, marker = next(extras)
            except StopIteration:
                raise ValueError("too many series outside the three model families to tell apart") from None
            styles[name] = _Series(color, marker, label)
        elif key == family:
            styles[name] = _Series(MODEL_COLORS[family], MODEL_MARKERS[family], label)
        else:
            position = variants.get(family, 0)
            variants[family] = position + 1
            if position >= len(_VARIANT_MARKERS):
                raise ValueError(f"too many variants of {MODEL_LABELS[family]} to tell apart in one figure")
            styles[name] = _Series(MODEL_COLORS[family], _VARIANT_MARKERS[position], label, filled=False)
    return styles


def _handle(series: _Series, line: bool = True) -> Line2D:
    open_marker = {} if series.filled else dict(markerfacecolor=SURFACE, markeredgecolor=series.color, markeredgewidth=1.2)
    return Line2D([], [], color=series.color, marker=series.marker, linestyle="-" if line else "none",
                  label=series.label, **open_marker)


def _label_above(ax, text: str, x: float, align: str = "right") -> None:
    """A note just above the plot frame at data position ``x``, where it cannot run into the data."""
    ax.annotate(text, xy=(x, 1), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points",
                ha=align, va="bottom", fontsize=7, color=INK_SECONDARY)


class _Bar(Patch):
    """A bar from ``base`` to ``value`` with a rounded data end and a square baseline end.

    The corner radius is in points, so the outline is built in display space
    each time the bar is drawn; a radius in data units would be stretched by
    the axes.
    """

    def __init__(self, low, high, base, value, *, horizontal: bool = False, radius: float = 2.5, **kwargs):
        super().__init__(**kwargs)
        self._span = (low, high, base, value)
        self._horizontal = horizontal
        self._radius = radius
        self.set_transform(IdentityTransform())

    def get_path(self) -> OutlinePath:
        low, high, base, value = self._span
        corners = np.array([(low, base), (low, value), (high, value), (high, base)], dtype=float)
        if self._horizontal:
            corners = corners[:, ::-1]
        p0, p1, p2, p3 = self.axes.transData.transform(corners)
        length, thickness = np.hypot(*(p1 - p0)), np.hypot(*(p2 - p1))
        radius = min(self._radius * self.get_figure().dpi / 72, thickness / 2, length)
        if not radius > 0:
            return OutlinePath([p0, p1, p2, p3, p0], closed=True)
        along, across = (p1 - p0) / length * radius, (p2 - p1) / thickness * radius
        vertices = [p0, p1 - along, p1, p1 + across, p2 - across, p2, p2 - along, p3, p0]
        codes = [OutlinePath.MOVETO, OutlinePath.LINETO, OutlinePath.CURVE3, OutlinePath.CURVE3, OutlinePath.LINETO,
                 OutlinePath.CURVE3, OutlinePath.CURVE3, OutlinePath.LINETO, OutlinePath.CLOSEPOLY]
        return OutlinePath(vertices, codes)


def plot_class_balance(counts: dict) -> Figure:
    """Patches per risk tier in each split; ``counts`` is ``manifest["counts"]``.

    Counts are positions on a log axis, so the hazard tier, about 1% of the
    patches, reads as easily as the other two; its count and share are also
    written next to it. Each tier has its own line within a split, so two
    tiers of nearly equal size do not hide each other. Markers are used and
    not bars, because a bar has no honest length on a log axis.
    """
    if not counts:
        raise ValueError("counts is empty; pass manifest['counts']")
    splits = list(counts)
    values = np.array([[counts[split][tier] for tier in TIERS] for split in splits], dtype=float)
    if not (values > 0).any():
        raise ValueError("every tier count is zero")
    fig, ax = _figure(SINGLE_COLUMN, 0.72 + 0.46 * len(splits))
    low = 10.0 ** math.floor(math.log10(values[values > 0].min()) - 0.3)
    high = 10.0 ** math.ceil(math.log10(values.max() * 1.2))
    for row, split in enumerate(splits):
        total = values[row].sum()
        for k, tier in enumerate(TIERS):
            lane = row + 0.25 * (k - 1)
            if values[row, k] > 0:
                ax.plot(values[row, k], lane, linestyle="none", marker=TIER_MARKERS[tier], color=TIER_COLORS[tier],
                        zorder=3)
            if k == HAZARD and total:
                ax.annotate(f"{values[row, k]:,.0f} ({values[row, k] / total:.1%})", (max(values[row, k], low), lane),
                            xytext=(6.5, 0), textcoords="offset points", va="center_baseline", fontsize=7)
        name = dict(xy=(0, row), xycoords=("axes fraction", "data"), textcoords="offset points", ha="right")
        ax.annotate(SPLIT_LABELS.get(split, str(split)), xytext=(-7, 1), va="bottom", **name)
        ax.annotate(f"{total:,.0f} patches", xytext=(-7, -1.5), va="top", fontsize=6.5, color=INK_SECONDARY, **name)
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(len(splits) - 0.5, -0.5)
    ax.xaxis.set_major_locator(LogLocator(numticks=12))
    ax.xaxis.set_major_formatter(FuncFormatter(_compact))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Patches (log scale)")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], linestyle="none", marker=TIER_MARKERS[tier], color=TIER_COLORS[tier],
                      label=_title_case(tier)) for tier in TIERS]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(TIERS))
    return fig


def plot_split_timeline(images: pd.DataFrame, index: pd.DataFrame) -> Figure:
    """Hazard patches in each time window, in mission order, with the validation windows shaded.

    ``images`` and ``index`` are the tables of ``patch_index.load_index``; only
    rows with a time window (train and val) are used, and hazard means the
    ``label`` column. The shading spans the full height, so a validation window
    with no hazard patch is still marked. The top axis gives mission time in
    sols (Mars days of 88,775 s) counted from the first image.
    """
    timed = images[images["window"] >= 0]
    if timed.empty:
        raise ValueError("no image has a time window; the train and val rows are needed")
    windows = timed.groupby("window").agg(split=("split", "first"), start=("sclk", "min"), end=("sclk", "max"))
    patches = index[index["window"] >= 0]
    hazard = (
        patches.loc[patches["label"] == HAZARD].groupby("window").size().reindex(windows.index, fill_value=0).to_numpy()
    )
    is_val = (windows["split"].astype(str) == "val").to_numpy()
    n, x = len(windows), np.arange(len(windows))

    fig, ax = _figure(DOUBLE_COLUMN, 2.1)
    half = min(0.3, 0.02 * n)  # bars fill 60% of a window's slot but stay thin when the windows are few
    for k in np.flatnonzero(is_val):
        ax.axvspan(k - 0.5, k + 0.5, facecolor=GRID, edgecolor="none", zorder=0)
    for k in np.flatnonzero(hazard):
        ax.add_artist(_Bar(k - half, k + half, 0, hazard[k], facecolor=TIER_COLORS["hazard"], edgecolor="none",
                           zorder=2))
    top = max(int(hazard.max()), 1)
    if hazard.any():
        ax.annotate(f"{top:,}", (int(hazard.argmax()), top), xytext=(0, 2), textcoords="offset points", ha="center",
                    va="bottom", fontsize=7)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, top * 1.12)
    step = max(1, round(n / 8 / 5) * 5) if n > 12 else 1
    ax.set_xticks(x[::step], [str(w) for w in windows.index[::step]])
    ax.set_xlabel("Time window, in mission order")
    ax.set_ylabel("Hazard patches")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

    # Window k covers x in [k - 0.5, k + 0.5]; map mission time onto that axis for the sol ticks.
    start, end = windows["start"].to_numpy(dtype=float), windows["end"].to_numpy(dtype=float)
    edges = np.concatenate([start[:1], (end[:-1] + start[1:]) / 2, end[-1:]])
    sols = (edges - edges[0]) / 88775.244
    ticks = [t for t in MaxNLocator(nbins=6).tick_values(0, sols[-1]) if 0 <= t <= sols[-1]]
    sol_axis = ax.secondary_xaxis("top")
    sol_axis.set_xticks(np.interp(ticks, sols, np.arange(n + 1) - 0.5), [f"{t:,g}" for t in ticks])
    sol_axis.set_xlabel("Mission sol (from the first image)")
    sol_axis.spines["top"].set_visible(False)

    label = f"Validation window ({int(is_val.sum())} of {n})"
    ax.legend(handles=[Patch(facecolor=GRID, edgecolor="none", label=label)], loc="upper right",
              bbox_to_anchor=(1.0, -0.135), borderaxespad=0)  # under the axis, level with its label
    return fig


def plot_confusion(confusion, class_names, *, normalize: bool = True, title: str | None = None) -> Figure:
    """Confusion matrix with true classes in rows and predicted classes in columns.

    With ``normalize`` each cell shows its share of the row (the recall of that
    class on the diagonal) with the count beneath, and is shaded by the share.
    Without it the cells show and are shaded by the counts.
    """
    cm = np.asarray(confusion, dtype=float)
    n = len(class_names)
    if cm.shape != (n, n):
        raise ValueError(f"expected a {n}x{n} confusion matrix for classes {list(class_names)}, got shape {cm.shape}")
    support = cm.sum(axis=1, keepdims=True)
    share = np.divide(cm, support, out=np.full_like(cm, np.nan), where=support > 0)
    shade = np.nan_to_num(share) if normalize else cm / max(cm.max(), 1.0)
    cell = 0.52  # inches; three 3-class matrices then fit across a 7 in page
    fig, ax = _figure(0.74 + cell * n, 0.56 + cell * n + (0.2 if title else 0.0))
    edges = np.arange(n + 1) - 0.5
    ax.pcolormesh(edges, edges, shade, cmap=SEQUENTIAL, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=1.5)
    for (i, j), count in np.ndenumerate(cm):
        ink = _ink_on(SEQUENTIAL(shade[i, j]))
        if not normalize:
            ax.text(j, i, f"{count:,.0f}", ha="center", va="center", color=ink)
            continue
        if not math.isfinite(share[i, j]):
            text = "n/a"
        elif 0 < share[i, j] < 0.0005:
            text = "<0.1%"
        else:
            text = f"{share[i, j]:.1%}"
        ax.text(j, i - 0.1, text, ha="center", va="center", color=ink)
        ax.text(j, i + 0.24, f"{count:,.0f}", ha="center", va="center", fontsize=6.5, color=ink)
    names = [_title_case(name) for name in class_names]
    ax.set_xticks(range(n), names)
    ax.set_yticks(range(n), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.tick_params(length=0)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)
    return fig


def plot_hazard_pr(evals: dict[str, dict], *, target_recall: float = 0.95) -> Figure:
    """Hazard precision-recall curve of each model; ``evals`` maps a model name to its ``metrics.evaluate`` dict.

    The marker on each curve is the operating point tuned to ``target_recall``
    on these same data. All markers share that recall, and the precisions can
    coincide too, so the markers are open and shrink from one model to the next:
    coinciding points show as nested outlines. The dashed lines are the target
    recall and the hazard prevalence, which is the precision of flagging patches
    at random. Precision is on a log axis: hazard is so rare that most of each
    curve lies within a few percent of the baseline, where a linear axis would
    show nothing. A model whose evaluation holds no hazard patch has no curve
    and is left out.
    """
    if not evals:
        raise ValueError("evals is empty")
    styles = _series_styles(evals)
    series = [(styles[name], evaluation["hazard_curve"], _tuned_point(evaluation, target_recall))
              for name, evaluation in evals.items() if evaluation["hazard_curve"].get("recall")]
    if not series:
        raise ValueError("no evaluation holds a hazard patch, so there is no curve to draw")
    fig, ax = _figure(SINGLE_COLUMN + 2.1, 2.45)
    handles, prevalence = [], []
    for k, (style, curve, point) in enumerate(series):
        precision = np.array(curve["precision"], dtype=float)
        precision[precision <= 0] = np.nan  # zero has no place on a log axis; it can only occur before the first hit
        ax.plot(curve["recall"], precision, color=style.color, zorder=3, clip_on=False)
        ax.plot(_num(point["recall"]), _num(point["precision"]), linestyle="none", marker=style.marker,
                color=style.color, markerfacecolor="none", markeredgecolor=style.color, markeredgewidth=1.3,
                markersize=max(4.5, 9.5 - 3.0 * k), zorder=4, clip_on=False)
        handles.append(_handle(style._replace(label=f"{style.label} (AUPRC {_num(curve['auprc']):.2f})",
                                              filled=False)))
        prevalence.append(_num(curve["prevalence"]))
    ax.axvline(target_recall, color=INK_MUTED, linewidth=0.8, linestyle=REFERENCE_DASH, zorder=1)
    _label_above(ax, f"target recall {_percent(target_recall)}", target_recall)
    for level in sorted(set(prevalence)):
        ax.axhline(level, color=INK_MUTED, linewidth=0.8, linestyle=REFERENCE_DASH, zorder=1)
    spread = f"{min(prevalence):.2%}" if math.isclose(min(prevalence), max(prevalence)) else (
        f"{min(prevalence):.2%} to {max(prevalence):.2%}")
    handles.append(Line2D([], [], color=INK_MUTED, linewidth=0.8, linestyle=REFERENCE_DASH,
                          label=f"hazard prevalence {spread} (random flags)"))
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(FuncFormatter(_percent))
    ax.set_yscale("log")
    below = min(prevalence) / 1.25  # the axis starts at the next 1, 2 or 5 below the baseline
    decade = 10.0 ** math.floor(math.log10(below))
    ax.set_ylim(max(step for step in (1, 2, 5) if step * decade <= below) * decade, 1)
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=20))
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Hazard recall")
    ax.set_ylabel("Hazard precision (log scale)")
    ax.grid(axis="x")
    # The legend, which also names the baseline, sits outside the axes, where it cannot hide a curve: at the
    # right, where it costs width and not height, so the figure takes few lines of a page.
    fig.legend(handles=handles, loc="outside right upper", ncols=1)
    return fig


def plot_threshold_sensitivity(results: list[dict]) -> Figure:
    """Hazard results against the labelling threshold; one ``sensitivity.run_sensitivity`` dict per model.

    The x axis is the share of big rock at which the evaluation labels call a
    patch hazard. A heavy line with filled markers joins the models trained at
    that same threshold: what the project would report had it used that
    threshold throughout. A thin line with open markers is the model trained at
    the reference threshold, scored against the other labels.
    """
    if not results:
        raise ValueError("results is empty")
    thresholds = [float(t) for t in results[0]["thresholds"]]
    if any([float(t) for t in result["thresholds"]] != thresholds for result in results):
        raise ValueError("the results were run on different threshold grids and cannot share an axis")
    reference, target = float(results[0]["reference"]), float(results[0]["target_recall"])
    with_reference = reference in thresholds
    styles = _series_styles([result["name"] for result in results])

    def recall_at_budget(scored: dict, share: float = 0.10) -> float:
        for entry in scored.get("budgets", ()):
            if abs(float(entry["alert_rate"]) - share) < 1e-9:
                return _num(entry["recall"])
        raise ValueError(f"the results hold no recall at {share:.0%} of patches flagged")

    # The three measures of the report's sensitivity table, none of which depends on a decision rule.
    panels = (
        ("AUPRC", lambda scored: _num(scored["hazard_curve"]["auprc"])),
        ("Recall at 10% flagged", recall_at_budget),
        (f"Flagged for {target:.0%} recall", lambda scored: _num(_tuned_point(scored, target)["alert_rate"])),
    )
    lines, hazard = [], set()  # per model and panel: the values on the diagonal and along the reference row
    for result in results:
        grid = {(float(c["train_threshold"]), float(c["eval_threshold"])): c["eval"] for c in result["cells"]}
        matched = [[metric(grid[t, t]) for t in thresholds] for _, metric in panels]
        fixed = [[metric(grid[reference, t]) for t in thresholds] if with_reference else [] for _, metric in panels]
        lines.append((styles[result["name"]], matched, fixed))
        hazard.add(tuple(grid[t, t]["support"][TIERS[HAZARD]] for t in thresholds))

    fig, axes = _figure(SINGLE_COLUMN, 3.5, 2, 2)
    x = np.arange(len(thresholds))
    # The reference series mostly coincides with the matched one. Drawn as a larger open marker on top,
    # it shows as a ring around the filled marker instead of disappearing behind it.
    open_marks = dict(linewidth=0.8, markersize=9.5, markerfacecolor="none", markeredgewidth=0.9)
    for k, (ax, (title, _)) in enumerate(zip(axes.flat, panels)):
        for style, matched, fixed in lines:
            if with_reference:
                ax.plot(x, fixed[k], color=style.color, marker=style.marker, markeredgecolor=style.color, zorder=4,
                        clip_on=False, **open_marks)
            ax.plot(x, matched[k], color=style.color, marker=style.marker, zorder=3, clip_on=False)
        ax.set_title(title, fontweight="normal")
        ax.set_xticks(x, [f"{t:.0%}" for t in thresholds])
        ax.set_xlim(-0.35, len(thresholds) - 0.65)
        ax.set_ylim(0, _rate_top([v for _, matched, fixed in lines for v in matched[k] + fixed[k]]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if k > 0:  # recall and the flagged share are rates; AUPRC is an area
            ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    fig.supxlabel("Share of big rock that makes a patch hazard\n(in the evaluation labels)", fontsize=8,
                  color=INK_SECONDARY)

    key = axes[1, 1]
    key.set_axis_off()
    handles = [_handle(style) for style, _, _ in lines]
    handles.append(Line2D([], [], color=INK_SECONDARY, marker="o", label="trained at that threshold"))
    if with_reference:
        handles.append(Line2D([], [], color=INK_SECONDARY, marker="o", markeredgecolor=INK_SECONDARY,
                              label=f"trained at {reference:.0%}", **open_marks))
    key.legend(handles=handles, loc="upper left", borderaxespad=0, handlelength=2.2, fontsize=7)
    if len(hazard) == 1:  # every model was scored on the same patches, so one note of counts covers them all
        note = (f"Hazard patches scored\nat {', '.join(f'{t:.0%}' for t in thresholds)}:\n"
                f"{', '.join(f'{count:,}' for count in hazard.pop())}")
        key.text(0, 0, note, transform=key.transAxes, va="bottom", fontsize=7, color=INK_SECONDARY, linespacing=1.3)
    return fig


def plot_fold_variability(cv_results: list[dict]) -> Figure:
    """Hazard recall and precision in each cross-validation fold; one ``classical.run_cv`` dict per model.

    Both are taken at the fold's transferred threshold, which was tuned to the
    target recall on other windows of the mission. A marker's distance from the
    dashed target line is therefore what the tuning failed to carry over to new
    terrain. The last column pools all folds; its bar is the bootstrap interval
    over time windows when the result has one.
    """
    if not cv_results:
        raise ValueError("cv_results is empty")
    styles = _series_styles([result["name"] for result in cv_results])
    first = cv_results[0]
    target = _num(first["target_recall"] if "target_recall" in first else first["eval"]["tuned"][0]["target_recall"])
    folds = sorted({record["fold"] for result in cv_results for record in result["folds"]})
    supports = {tuple(sorted((record["fold"], record["n_hazard_eval"]) for record in result["folds"]))
                for result in cv_results}
    n_hazard = dict(supports.pop()) if len(supports) == 1 else None  # None: the models were scored on different patches
    measures = ("recall", "precision")
    series = []  # per model and measure: the value in each fold, the pooled value and its interval
    for result in cv_results:
        by_fold = {record["fold"]: record["transferred"] for record in result["folds"]}
        pooled = result["transferred"]
        intervals = pooled.get("ci") or {}
        series.append((styles[result["name"]], {
            key: ([_num(by_fold[fold][key]) if fold in by_fold else math.nan for fold in folds],
                  _num(pooled[key]),
                  [_num(v) for v in intervals.get(key) or ()])
            for key in measures}))

    fig, axes = _figure(SINGLE_COLUMN, 3.2, 2, 1, sharex=True)
    pooled_x = len(folds) + 0.25
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * 0.2
    drawn = {key: [] for key in measures}
    for (style, values), offset in zip(series, offsets):
        for ax, key in zip(axes, measures):
            per_fold, center, interval = values[key]
            marker = dict(linestyle="none", marker=style.marker, color=style.color, zorder=3, clip_on=False)
            ax.plot(np.arange(len(folds)) + offset, per_fold, **marker)
            if len(interval) == 2 and all(math.isfinite(v) for v in interval):
                ax.plot([pooled_x + offset] * 2, interval, color=style.color, linewidth=1.0, zorder=2)
                drawn[key] += interval
            ax.plot(pooled_x + offset, center, **marker)
            drawn[key] += [*per_fold, center]
    recall_axis, precision_axis = axes
    recall_axis.axhline(target, color=INK_MUTED, linewidth=0.8, linestyle=REFERENCE_DASH, zorder=1)
    _label_above(recall_axis, f"dashed: the target recall, {_percent(target)}", pooled_x + 0.5)
    floor = _unit_floor(drawn["recall"] + [target])
    recall_axis.set_ylim(floor, 1.0 + 0.04 * (1.0 - floor))  # a little headroom, so a marker at 1 stays in the frame
    recall_axis.yaxis.set_major_locator(MultipleLocator(0.05 if floor >= 0.7 else 0.1 if floor >= 0.4 else 0.2))
    recall_axis.set_ylabel("Hazard recall")
    precision_axis.set_ylim(0, _rate_top(drawn["precision"]))
    precision_axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for ax in axes:
        ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    precision_axis.set_ylabel("Hazard precision")
    for ax in axes:
        ax.axvline(len(folds) - 0.4, color=AXIS, linewidth=0.6, zorder=1)
    names = [str(fold) for fold in folds] + ["all"]
    if n_hazard:
        counts = [n_hazard[fold] for fold in folds]
        names = [f"{name}\n{count:,}" for name, count in zip(names, [*counts, sum(counts)])]
    precision_axis.set_xticks([*range(len(folds)), pooled_x], names)
    precision_axis.set_xlim(-0.5, pooled_x + 0.5)
    precision_axis.set_xlabel("Evaluation fold" + (", with its number of hazard patches" if n_hazard else ""))
    fig.legend(handles=[_handle(style, line=False) for style, _ in series], loc="outside upper center",
               ncols=len(series))
    return fig


def plot_window_recall(cv_results: list[dict], *, min_hazard: int = 40) -> Figure:
    """Hazard recall and share of patches flagged in each time window; one ``classical.run_cv`` dict per model.

    The pooled cross-validation result is an average over the whole mission.
    This figure shows what it averages. Each window is decided at the threshold
    of its fold, which was tuned to the target recall on the other folds. Recall
    is drawn only for windows with at least ``min_hazard`` hazard patches, where
    it means something; the flagged share is drawn for every window. The lowest
    recall of each model is labeled, in one note per window that names the
    models when several share their weakest window.
    """
    if not cv_results:
        raise ValueError("cv_results is empty")
    styles = _series_styles([result["name"] for result in cv_results])
    target = _num(cv_results[0]["target_recall"])
    n_windows = max(w["window"] for result in cv_results for w in result["windows"]) + 1
    fig, (recall_axis, share_axis) = _figure(DOUBLE_COLUMN, 2.75, 2, 1, sharex=True)
    offsets = (np.arange(len(cv_results)) - (len(cv_results) - 1) / 2) * 0.3
    recalls, shares, weakest = [], [], {}
    for result, offset in zip(cv_results, offsets):
        style = styles[result["name"]]
        marker = dict(linestyle="none", marker=style.marker, color=style.color, markersize=5.5, zorder=3, clip_on=False)
        rich = [w for w in result["windows"] if w["n_hazard"] >= min_hazard]
        if rich:
            recall_axis.plot([w["window"] + offset for w in rich], [_num(w["recall"]) for w in rich], **marker)
        share_axis.plot([w["window"] + offset for w in result["windows"]],
                        [_num(w["flagged_share"]) for w in result["windows"]], **marker)
        recalls += [_num(w["recall"]) for w in rich]
        shares += [_num(w["flagged_share"]) for w in result["windows"]]
        if rich:
            worst = min(rich, key=lambda w: _num(w["recall"]))
            weakest.setdefault(worst["window"], []).append(
                (worst["window"] + offset, _num(worst["recall"]), style.label))
    # One note per weakest window, at its lowest marker. Separate notes for models that share a window would
    # print over each other when the values are close, so one note names them, in legend order.
    for window, points in weakest.items():
        y = min(value for _, value, _ in points)
        values = (f"{points[0][1]:.0%}" if len(points) == 1 else
                  ", ".join(f"{value:.0%} ({label if label.isupper() else label[:1].lower() + label[1:]})"
                            for _, value, label in points))
        recall_axis.annotate(f"window {window}: {values}",
                             xy=(max(px for px, _, _ in points), y), xytext=(6, -1), textcoords="offset points",
                             ha="left", va="center", fontsize=7, color=INK_SECONDARY)
    recall_axis.axhline(target, color=INK_MUTED, linewidth=0.8, linestyle=REFERENCE_DASH, zorder=1)
    _label_above(recall_axis, f"dashed: the target recall, {_percent(target)}", n_windows - 0.5)
    floor = _unit_floor(recalls + [target])
    recall_axis.set_ylim(floor, 1.0 + 0.04 * (1.0 - floor))
    recall_axis.yaxis.set_major_locator(MultipleLocator(0.05 if floor >= 0.7 else 0.1 if floor >= 0.4 else 0.2))
    recall_axis.set_ylabel("Hazard recall")
    share_axis.set_ylim(0, _rate_top(shares))
    share_axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for ax in (recall_axis, share_axis):
        ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    share_axis.set_ylabel("Share of patches flagged")
    share_axis.set_xticks(range(0, n_windows, 5))
    share_axis.set_xlim(-0.8, n_windows - 0.2)
    share_axis.set_xlabel(f"Time window, in mission order (recall shown where a window has at least {min_hazard} "
                          "hazard patches)")
    if len(cv_results) > 1:
        fig.legend(handles=[_handle(styles[result["name"]], line=False) for result in cv_results],
                   loc="outside upper center", ncols=len(cv_results))
    return fig


def plot_test_set_options(options: pd.DataFrame, *, target: int = 500) -> Figure:
    """Hazard patches each expert-label variant gives the test set, against the per-class target.

    ``options`` has one row per variant and source with the columns ``variant``
    (min1, min2, min3: how many of the three experts must agree on a pixel),
    ``source`` (Curiosity, MER) and ``hazard_patches``. Sources are stacked,
    the first one in the full hazard color.
    """
    missing = {"variant", "source", "hazard_patches"} - set(options.columns)
    if missing:
        raise ValueError(f"options is missing the columns {sorted(missing)}")
    if options.empty:
        raise ValueError("options has no rows")
    variants, sources = list(dict.fromkeys(options["variant"])), list(dict.fromkeys(options["source"]))
    count = options.groupby(["variant", "source"])["hazard_patches"].sum()
    strength = np.linspace(1.0, 0.4, len(sources)) if len(sources) > 1 else [1.0]
    colors = [_tint(TIER_COLORS["hazard"], s) for s in strength]

    fig, ax = _figure(SINGLE_COLUMN, 0.95 + 0.3 * len(variants))
    longest = 0.0
    for row, variant in enumerate(variants):
        parts = [float(count.get((variant, source), 0)) for source in sources]
        left = 0.0
        for k, part in enumerate(parts):
            if part > 0:
                last = not any(parts[k + 1:])
                ax.add_artist(_Bar(row - 0.26, row + 0.26, left, left + part, horizontal=True,
                                   radius=2.5 if last else 0, facecolor=colors[k], edgecolor="none", zorder=2))
                if left > 0:  # a gap in the surface color separates the segments
                    ax.plot([left, left], [row - 0.26, row + 0.26], color=SURFACE, linewidth=1.2,
                            solid_capstyle="butt", zorder=3)
            left += part
        text = f"{left:,.0f}" if len(parts) < 2 else " + ".join(f"{p:,.0f}" for p in parts) + f" = {left:,.0f}"
        ax.annotate(text, (left, row), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
        longest = max(longest, left)
    ax.axvline(target, color=INK_MUTED, linewidth=0.8, linestyle=REFERENCE_DASH, zorder=1)
    _label_above(ax, f"target: {target:,} per class", target)
    ax.set_xlim(0, max(target, longest) * 1.1)
    ax.set_ylim(len(variants) - 0.5, -0.5)
    ax.set_yticks(range(len(variants)), [VARIANT_LABELS.get(v, str(v)) for v in variants])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Hazard patches in the expert test set")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    if len(sources) > 1:
        fig.legend(handles=[Patch(facecolor=c, edgecolor="none", label=str(s)) for c, s in zip(colors, sources)],
                   loc="outside upper left", ncols=len(sources), handlelength=1.2, handleheight=0.8)
    return fig


def plot_recall_vs_compute(rows: pd.DataFrame) -> Figure:
    """Hazard recall of each model against what it costs to run.

    ``rows`` has the columns ``model``, ``recall_at_10`` (hazard recall with
    10% of the patches flagged, which needs no threshold), ``latency_ms``
    (milliseconds per frame on one thread, feature extraction included) and
    ``size_bytes``. Latency and size are two different scales, so each gets its
    own panel next to a shared recall axis. Latency is on a linear axis from
    zero: the models lie within one order of magnitude, and on a log axis the
    ones that take about equally long would sit on top of each other. Size
    spans six orders of magnitude and is on a log axis.
    """
    columns = (("latency_ms", "Latency per frame (ms)"), ("size_bytes", "Model size"))
    missing = {"model", "recall_at_10", *(c for c, _ in columns)} - set(rows.columns)
    if missing:
        raise ValueError(f"rows is missing the columns {sorted(missing)}")
    if rows.empty:
        raise ValueError("rows has no models")
    if not (rows[[c for c, _ in columns]] > 0).all().all():
        raise ValueError("latency_ms and size_bytes must be positive")
    styles = _variant_styles(list(dict.fromkeys(rows["model"])))
    # The legend is a list at the right: a variant's label continues the line of its model above it.
    fig, axes = _figure(SINGLE_COLUMN + 1.75, 2.2, 1, 2, sharey=True)
    fig.get_layout_engine().set(wspace=0.12)  # keeps the end tick labels of the two panels apart
    for ax, (column, label) in zip(axes, columns):
        for model, style in styles.items():
            mine = rows[rows["model"] == model]
            # Variants of one model can share its size and nearly its recall. They are open and lie underneath,
            # so the model's filled marker stays visible inside the variant's outline.
            # A triangle covers less area than a disc or a square of the same nominal size.
            look = (dict(markersize=7.5 if style.marker == "^" else 6.0, markeredgecolor=SURFACE, markeredgewidth=0.8,
                         zorder=4) if style.filled else
                    dict(markersize=9.0, markerfacecolor="none", markeredgecolor=style.color, markeredgewidth=1.2,
                         zorder=3))
            ax.plot(mine[column], mine["recall_at_10"], linestyle="none", marker=style.marker, color=style.color,
                    clip_on=False, **look)
        if column == "latency_ms":
            ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(0.0, float(rows[column].max()))
            top = ticks[-1] if ticks[-1] > rows[column].max() else ticks[-1] + (ticks[1] - ticks[0])
            ax.set_xlim(0.0, top)
            ax.set_xticks([tick for tick in ticks if tick <= top] + ([top] if top > ticks[-1] else []))
            ax.xaxis.set_major_formatter(FuncFormatter(_compact))
        else:
            ax.set_xscale("log")
            ax.set_xlim(10.0 ** math.floor(math.log10(rows[column].min() / 2)),
                        10.0 ** math.ceil(math.log10(rows[column].max() * 2)))
            ax.xaxis.set_major_locator(LogLocator(numticks=5))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_major_formatter(FuncFormatter(_bytes))
        ax.set_xlabel(label)
        ax.grid(axis="x")
    recall = rows["recall_at_10"].astype(float)
    # Tenths that leave room around the points: models a few points apart should not sit on the frame.
    axes[0].set_ylim(max(0.0, math.floor((recall.min() - 0.02) * 10) / 10),
                     min(1.0, math.ceil((recall.max() + 0.02) * 10) / 10))
    axes[0].yaxis.set_major_formatter(FuncFormatter(_percent))
    axes[0].set_ylabel("Hazard recall at 10% flagged")
    fig.legend(handles=[_handle(style, line=False) for style in styles.values()], loc="outside right upper", ncols=1)
    return fig


def plot_patch_gallery(
    index: pd.DataFrame, data_root=None, *, per_tier: int = 6, seed: int = 0, patch_size: int = 128
) -> Figure:
    """Example patches of each risk tier, one row per tier, drawn at random from ``index``.

    Patches of one row come from different images where the tier has enough of
    them. Navcam frames are dark, so each patch is stretched for display: its
    2nd to 98th percentile of intensity runs from black to white. The models
    are given the stored values, not these.
    """
    import patch_store  # imported here so the other figures work without the image data

    if per_tier < 1:
        raise ValueError(f"per_tier must be at least 1, got {per_tier}")
    rng = np.random.default_rng(seed)
    tier_of, image_of = index["label"].to_numpy(), index["image_id"].to_numpy()
    chosen = []
    for tier in range(len(TIERS)):
        rows = rng.permutation(np.flatnonzero(tier_of == tier))
        first = np.sort(np.unique(image_of[rows], return_index=True)[1])  # one patch per image comes first
        chosen.append(np.concatenate([rows[first], np.delete(rows, first)])[:per_tier])
    if not sum(len(rows) for rows in chosen):
        raise ValueError("the index has no patches to show")
    pixels = patch_store.load_patches(index.iloc[np.concatenate(chosen)], data_root, patch_size=patch_size, n_jobs=1)

    width = DOUBLE_COLUMN if per_tier > 4 else SINGLE_COLUMN
    tile = (width - 0.66) / per_tier
    fig, axes = _figure(width, len(TIERS) * tile + 0.08, len(TIERS), per_tier, squeeze=False)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0, hspace=0)
    shown = iter(pixels)
    for tier, (name, rows) in enumerate(zip(TIERS, chosen)):
        for column, ax in enumerate(axes[tier]):
            ax.set_axis_off()
            if column < len(rows):
                patch = next(shown)
                dark, bright = np.percentile(patch, (2, 98))
                bright = max(bright, dark + 24)  # a featureless patch stays flat instead of turning into noise
                ax.imshow(patch, cmap="gray", vmin=dark, vmax=bright, interpolation="none")
        key = axes[tier, 0]
        key.add_patch(Rectangle((-0.09, 0), 0.045, 1, transform=key.transAxes, facecolor=TIER_COLORS[name],
                                edgecolor="none", clip_on=False))
        key.text(-0.14, 0.5, _title_case(name), transform=key.transAxes, ha="right", va="center")
    return fig
