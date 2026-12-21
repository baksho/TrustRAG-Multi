"""Figures must use a serif typeface for every piece of text."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib import font_manager as fm

from trustrag.evaluation import plots

# Faces that may legitimately be picked from SERIF_FAMILIES (matched on family name).
SERIF_FACES = {n.lower() for n in plots.SERIF_FAMILIES}


def _texts(fig):
    out = []
    for ax in fig.axes:
        out += [ax.title, ax.xaxis.label, ax.yaxis.label]
        out += ax.get_xticklabels() + ax.get_yticklabels()
        out += list(ax.texts)
        leg = ax.get_legend()
        if leg is not None:
            out += list(leg.get_texts())
    return [t for t in out if t.get_text()]


def _assert_serif(fig):
    texts = _texts(fig)
    assert texts
    for t in texts:
        fp = t.get_fontproperties()
        assert fp.get_family() == ["serif"], (t.get_text(), fp.get_family())
        # the font file this text really resolves to must be one of the serif faces
        face = fm.get_font(fm.findfont(fp)).family_name.lower()
        assert face in SERIF_FACES, (t.get_text(), face)


def test_grouped_bars_are_serif():
    matplotlib.rcdefaults()  # simulate a notebook that never configured fonts
    series = {"A": [(0.5, 0.4, 0.6), (0.3, 0.2, 0.4)], "B": [(0.6, 0.5, 0.7), (np.nan, np.nan, np.nan)]}
    fig = plots.grouped_bars(["g1", "g2"], series, "Title", "Recall@5")
    _assert_serif(fig)


def test_alpha_curve_is_serif():
    matplotlib.rcdefaults()
    fig = plots.alpha_curve([0.0, 0.5, 1.0], [0.4, 0.5, 0.45], 0.5, "recall@5", "α search")
    _assert_serif(fig)


def test_use_serif_sets_global_default():
    matplotlib.rcdefaults()
    plots.use_serif()
    assert matplotlib.rcParams["font.family"] == ["serif"]
    assert matplotlib.rcParams["font.serif"] == plots.SERIF_FAMILIES


def test_multi_bars_are_serif_and_limited_to_four_series(tmp_path):
    matplotlib.rcdefaults()
    s = {n: [(0.5, 0.4, 0.6), (0.3, 0.2, 0.4)] for n in ("A", "B", "C", "D")}
    fig = plots.multi_bars(["e5", "bge"], s, "Title", "Recall@5", tmp_path / "m.png")
    _assert_serif(fig)
    assert (tmp_path / "m.png").stat().st_size > 0
    with pytest.raises(ValueError):
        plots.multi_bars(["e5"], {**s, "E": [(0.1, 0.0, 0.2)]}, "t", "x")


def test_alpha_stability_and_forest_are_serif():
    matplotlib.rcdefaults()
    fig = plots.alpha_stability({"e5": {"alphas": [0.9, 0.9, 0.8], "consensus": 0.9},
                                 "bge": {"alphas": [0.5, 0.6, 0.5], "consensus": 0.5}}, "α stability")
    _assert_serif(fig)
    matplotlib.rcdefaults()
    fig = plots.forest([("e5 + rr", 0.01, -0.01, 0.03, 0.4), ("bge + rr", 0.03, 0.01, 0.05, 0.01)],
                       "Primary comparison", "Δ recall@5")
    _assert_serif(fig)
