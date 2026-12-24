"""Check rendered images and artists without a display or original data."""

import matplotlib.image as mpimg
import numpy as np
import pytest
from matplotlib.figure import Figure

from mlbench.eda.plots import FIGURES, plot_summary
from mlbench.eda.statistics import summarize


@pytest.mark.parametrize("key", ["drug", "co2", "cancer"])
def test_aggregate_charts_are_readable_and_released(eda_data, key, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    store, _, directory = eda_data()
    report = summarize(store, key)
    rendered = []
    save = Figure.savefig

    def inspect(fig, path, **kwargs):
        rendered.append(fig)
        if path.name == "distributions.png":
            for ax in fig.axes:
                expected = report.validation.row_count - int(
                    "BareNuc" in ax.get_title(loc="left")
                )
                assert sum(p.get_height() for p in ax.patches) == expected
        if path.name == "categories.png":
            for ax in fig.axes:
                assert (
                    sum(p.get_width() for p in ax.patches)
                    == report.validation.row_count
                )
        text = " ".join(t.get_text() for a in fig.axes for t in a.get_yticklabels())
        assert "PRIVATE" not in text and "123456789" not in text
        save(fig, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect)
    plot_summary(report, directory)
    assert {p.name for p in directory.iterdir()} == set(FIGURES)
    assert len(rendered) == 3 and all(not fig.axes for fig in rendered)
    for path in directory.iterdir():
        pixels = mpimg.imread(path)
        assert min(pixels.shape[:2]) > 400
        assert np.ptp(pixels[:, :, :3]) > 0.5


def test_save_failure_also_releases_artists(eda_data, monkeypatch):
    store, _, directory = eda_data(drug=["33,M,HIGH,HIGH,drugA"])
    seen = []

    def fail(fig, *args, **kwargs):
        seen.append(fig)
        raise OSError("write failed")

    monkeypatch.setattr(Figure, "savefig", fail)
    with pytest.raises(OSError):
        plot_summary(summarize(store, "drug"), directory)
    assert len(seen) == 1 and not seen[0].axes
