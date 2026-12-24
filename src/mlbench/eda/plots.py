"""Static figures built exclusively from the aggregates written to JSON."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .statistics import Summary

INK = "#13314B"
BLUE = "#2963A5"
TEAL = "#007D79"
MUTED = "#496378"
GRID = "#DEE8EF"
TITLES = {"co2": "Vehicle ratings", "drug": "Drug labels", "cancer": "Cell samples"}
LABELS = {
    "ENGINESIZE": "Engine size",
    "FUELCONSUMPTION_CITY": "City fuel use",
    "FUELCONSUMPTION_HWY": "Highway fuel use",
    "FUELCONSUMPTION_COMB": "Combined fuel use",
    "FUELCONSUMPTION_COMB_MPG": "Combined economy",
    "CO2EMISSIONS": "CO₂ emissions",
    "VEHICLECLASS": "Vehicle class",
    "TRANSMISSION": "Transmission",
    "FUELTYPE": "Fuel type",
    "CYLINDERS": "Cylinders",
    "BP": "Blood pressure",
    "Drug": "Drug class",
    "Class": "Class code",
}
FIGURES = ("distributions.png", "categories.png", "quality.png")


@contextmanager
def _page(path: Path, summary: Summary, title: str, height: float) -> Iterator[Figure]:
    """Use an unmanaged Agg canvas and release artists even if saving fails."""
    with mpl.rc_context():
        mpl.rcdefaults()
        fig = Figure(figsize=(12, height), dpi=135, facecolor="white")
        FigureCanvasAgg(fig)
        try:
            report = summary.validation
            fig.text(
                0.055,
                1 - 0.41 / height,
                TITLES[report.dataset_id].upper(),
                color=TEAL,
                weight="bold",
                size=11,
            )
            fig.text(
                0.945,
                1 - 0.41 / height,
                f"{report.row_count:,} rows   /   {report.column_count} fields",
                color=MUTED,
                ha="right",
                size=11,
            )
            fig.text(0.055, 1 - 0.94 / height, title, size=22, color=INK, weight="bold")
            yield fig
            fig.savefig(path, format="png", metadata={"Software": "mlbench"})
        finally:
            fig.clear()


def _style(ax: Axes, title: str, horizontal: bool = False) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=10)
    ax.set_axisbelow(True)
    axis = ax.xaxis if horizontal else ax.yaxis
    axis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axis.grid(color=GRID, linewidth=0.8)


def _distributions(summary: Summary, path: Path) -> None:
    fields = [
        (name, c)
        for name, c in summary.columns.items()
        if c.histogram or c.kind == "ordinal"
    ]
    ordinal = summary.validation.dataset_id == "cancer"
    cols = 1 if len(fields) == 1 else 3
    rows = len(fields) // cols
    height = 1.65 + rows * (3.15 if cols == 3 else 4.1)
    title = "Ordinal scores by field" if ordinal else "Numeric distributions"
    with _page(path, summary, title, height) as fig:
        fig.subplots_adjust(
            left=0.083,
            right=0.95,
            bottom=0.56 / height,
            top=1 - 1.67 / height,
            wspace=0.33,
            hspace=0.53,
        )
        peak = max(
            (max(c.frequencies.values()) for _, c in fields if c.frequencies), default=0
        )
        for i, (name, col) in enumerate(fields):
            ax = fig.add_subplot(rows, cols, i + 1)
            label = LABELS.get(name, name)
            if col.histogram:
                hist = col.histogram
                ax.bar(
                    hist.edges[:-1],
                    hist.counts,
                    width=np.diff(hist.edges),
                    align="edge",
                    color=TEAL if col.role == "target" else BLUE,
                    edgecolor="white",
                    linewidth=1,
                )
                label += f" ({col.unit})"
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            else:
                scores = col.frequencies or {}
                ax.bar(list(scores), list(scores.values()), color=BLUE)
                ax.set_ylim(0, max(1, peak * 1.05))
                label += f"   ·   n = {sum(scores.values())}"
            _style(ax, label)
            ax.set_ylabel("Rows", color=MUTED)


def _bars(ax: Axes, title: str, counts: dict[str, int], target: bool) -> None:
    items = list(counts.items())
    if len(items) > 10:
        items.sort(key=lambda pair: (-pair[1], pair[0]))
    values = [n for _, n in items]
    bars = ax.barh(
        [label for label, _ in items],
        values,
        height=0.66,
        color=TEAL if target else BLUE,
    )
    _style(ax, title, horizontal=True)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * (1.55 if target else 1.25))
    labels = [f"{v:,}  ({v / sum(values):.1%})" if target else f"{v:,}" for v in values]
    ax.bar_label(bars, labels=labels, padding=5, color=INK, fontsize=10)
    ax.set_xlabel("Rows", color=MUTED)


def _categories(summary: Summary, path: Path) -> None:
    key = summary.validation.dataset_id
    if key == "co2":
        height = 11.0
        boxes = {
            "VEHICLECLASS": (0.25, 0.36, 0.27, 0.49),
            "TRANSMISSION": (0.64, 0.36, 0.30, 0.49),
            "FUELTYPE": (0.10, 0.075, 0.36, 0.17),
            "CYLINDERS": (0.61, 0.075, 0.33, 0.17),
        }
    elif key == "drug":
        height = 7.6
        boxes = {
            "Sex": (0.14, 0.56, 0.32, 0.22),
            "BP": (0.61, 0.56, 0.33, 0.22),
            "Cholesterol": (0.14, 0.10, 0.32, 0.29),
            "Drug": (0.61, 0.10, 0.33, 0.29),
        }
    else:
        height = 4.35
        boxes = {"Class": (0.09, 0.2, 0.85, 0.4)}
    title = "Class distribution" if key == "cancer" else "Category frequencies"
    with _page(path, summary, title, height) as fig:
        for name, box in boxes.items():
            col = summary.columns[name]
            assert col.frequencies
            _bars(
                fig.add_axes(box),
                LABELS.get(name, name),
                col.frequencies,
                col.role == "target",
            )


def _quality(summary: Summary, path: Path) -> None:
    v = summary.validation
    metrics = [
        ("Missing cells", sum(v.missing_counts.values())),
        ("Excess full rows", v.exact_duplicate_rows),
        ("Repeated profiles", v.duplicate_profile_groups),
        ("Conflicting profiles", v.conflicting_target_groups),
    ]
    if v.identifiers:
        ids = v.identifiers
        metrics.extend(
            [
                ("Distinct IDs", ids.distinct),
                ("Excess ID rows", ids.excess_rows),
                ("Repeated IDs", ids.repeated_groups),
                ("Conflicting IDs", ids.conflicting_target_groups),
            ]
        )
    height = 5.85 if v.identifiers else 4.45
    with _page(path, summary, "Data quality counts", height) as fig:
        for index, (label, value) in enumerate(metrics):
            x = 0.055 + index % 4 * 0.227
            y = 1 - (2.18 + index // 4 * 1.4) / height
            fig.text(x, y, f"{value:,}", color=TEAL, size=27, weight="bold")
            fig.text(x, y - 0.34 / height, label, size=12, color=INK)
        missing = [
            f"{name}   {col.missing_count} of {v.row_count} ({col.missing_percent:.2f}%)"
            for name, col in summary.columns.items()
            if col.missing_count
        ]
        note = (
            "   ·   ".join(missing)
            or f"No missing values across {v.column_count} fields"
        )
        if v.constant_columns:
            constants = (
                v.constant_columns[0]
                if len(v.constant_columns) == 1
                else str(len(v.constant_columns))
            )
            note += f"    /    Constant fields · {constants}"
        fig.text(0.055, 1.05 / height, note, color=INK, size=12, weight="bold")
        fig.text(
            0.055,
            0.58 / height,
            "Profiles and IDs count groups. Excess rows count copies after the first. Counts can overlap.",
            color=MUTED,
            size=11,
        )


def plot_summary(summary: Summary, directory: Path) -> None:
    """Render the three named PNGs without importing pyplot or opening a GUI."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, render in zip(
        FIGURES, (_distributions, _categories, _quality), strict=True
    ):
        render(summary, directory / name)
