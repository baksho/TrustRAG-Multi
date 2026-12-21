"""Result figures (matplotlib). Every bar carries its value label and a 95% CI.

Colors: validated two-slot categorical palette (blue, orange). The orange is
below 3:1 contrast on white, so values are always printed next to the bars
and every figure has a table counterpart in the notebook.

Typography: every figure uses a serif typeface (labels, ticks, legends, titles
and math text). Call :func:`use_serif` once in any notebook that draws its own
matplotlib figures; the functions in this module apply it themselves.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .retrieval_metrics import bootstrap_mean_ci  # noqa: F401  (re-export)

SERIES = ("#257de0", "#f47230")
# Four-slot categorical palette for figures with more series (checked with the dataviz validator:
# lightness band, chroma and normal-vision separation pass; the orange is below 3:1 contrast on white and the
# green-orange pair is close for protan viewers, so every bar also carries a hatch pattern, a printed value
# and a legend entry).
SERIES4 = ("#257de0", "#f47230", "#1f9d6b", "#8a5cc2")
HATCHES = ("", "//", "..", "xx")
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

# First available family wins. ``STIXGeneral`` ships inside matplotlib itself,
# so a Times-like serif face exists on every machine (including Colab);
# ``DejaVu Serif`` is the last resort and is bundled as well.
SERIF_FAMILIES = ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"]
SERIF_RC = {
    "font.family": "serif",
    "font.serif": SERIF_FAMILIES,
    "mathtext.fontset": "stix",  # math text uses STIX, matching the serif body text
}


def use_serif() -> None:
    """Make serif the default typeface for all matplotlib text in this session."""
    import matplotlib as mpl

    mpl.rcParams.update(SERIF_RC)


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.set_axisbelow(True)


def grouped_bars(
    groups: Sequence[str],
    series: dict[str, Sequence[tuple[float, float, float]]],
    title: str,
    xlabel: str,
    path: str | Path | None = None,
):
    """Horizontal grouped bars. ``series[name][i] = (mean, ci_low, ci_high)`` for group i.

    Missing values (NaN mean) are left blank.
    """
    import matplotlib.pyplot as plt

    use_serif()
    names = list(series)
    if len(names) > len(SERIES):
        raise ValueError(f"At most {len(SERIES)} series supported")
    n = len(groups)
    h = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * n * len(names) + 1.4))
    for si, name in enumerate(names):
        vals = series[name]
        y = np.arange(n) + (si - (len(names) - 1) / 2) * h
        for i, (m, lo, hi) in enumerate(vals):
            if np.isnan(m):
                continue
            ax.barh(y[i], m, height=h - 0.04, color=SERIES[si], label=name if i == 0 else None)
            ax.errorbar(m, y[i], xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=1, capsize=2)
            ax.text(hi + 0.01, y[i], f"{m:.3f}", va="center", ha="left", fontsize=8, color=INK)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(groups)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax)
    if len(names) > 1:
        ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def alpha_curve(alphas: Sequence[float], values: Sequence[float], best: float, metric: str,
                title: str, path: str | Path | None = None):
    import matplotlib.pyplot as plt

    use_serif()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(alphas, values, color=SERIES[0], linewidth=2, marker="o", markersize=5)
    bi = int(np.argmin(np.abs(np.asarray(alphas) - best)))
    ax.plot([alphas[bi]], [values[bi]], marker="o", markersize=9, markerfacecolor="none",
            markeredgecolor=INK, linestyle="none")
    # text sits in the empty band along the bottom of the axes and is joined to the best point by a thin arrow,
    # so it never covers a marker even when the optimum is at an end of the range
    ax.annotate(f"best α = {best:.2f}\n{metric} = {values[bi]:.3f}", (alphas[bi], values[bi]),
                xytext=(0.55, 0.12), textcoords="axes fraction", ha="center", va="center", fontsize=8, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.7})
    ax.set_xlabel("α (weight on dense)", color=INK)
    ax.set_ylabel(metric, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(color=GRID, linewidth=0.8)
    _style(ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def multi_bars(
    groups: Sequence[str],
    series: dict[str, Sequence[tuple[float, float, float]]],
    title: str,
    xlabel: str,
    path: str | Path | None = None,
    xlim: tuple[float, float] | None = None,
):
    """Horizontal grouped bars for up to four series, each ``(mean, ci_low, ci_high)`` per group.

    Series are told apart by colour *and* hatch, and every bar prints its value.
    """
    import matplotlib.pyplot as plt

    use_serif()
    names = list(series)
    if len(names) > len(SERIES4):
        raise ValueError(f"At most {len(SERIES4)} series supported")
    n = len(groups)
    h = 0.84 / len(names)
    fig, ax = plt.subplots(figsize=(7.8, 0.34 * n * len(names) + 1.6))
    hi_all = [hi for v in series.values() for (m, lo, hi) in v if not np.isnan(m)]
    for si, name in enumerate(names):
        y = np.arange(n) + (si - (len(names) - 1) / 2) * h
        first = True
        for i, (m, lo, hi) in enumerate(series[name]):
            if np.isnan(m):
                continue
            ax.barh(y[i], m, height=h - 0.05, color=SERIES4[si], hatch=HATCHES[si], edgecolor="white",
                    linewidth=0.0, label=name if first else None)
            first = False
            ax.errorbar(m, y[i], xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
            ax.text(hi + 0.008, y[i], f"{m:.3f}", va="center", ha="left", fontsize=7, color=INK)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(groups)
    ax.invert_yaxis()
    top = (max(hi_all) if hi_all else 1.0) + 0.09
    ax.set_xlim(*(xlim or (0, top)))
    ax.set_xlabel(xlabel, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax)
    # legend below the axes: it never covers a bar or a value label
    from matplotlib.transforms import offset_copy

    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(names), fontsize=8,
              bbox_transform=offset_copy(ax.transAxes, fig=fig, y=-46, units="points"))
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def alpha_stability(
    tuning: dict[str, dict], title: str, path: str | Path | None = None,
):
    """Tuned alpha per encoder: one dot per tuning sample (darker where samples agree) and the value used.

    ``tuning[encoder] = {"alphas": [...per sample...], "consensus": float}``.
    """
    import matplotlib.pyplot as plt

    use_serif()
    names = list(tuning)
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(names) + 1.5))
    for i, enc in enumerate(names):
        a = np.asarray(tuning[enc]["alphas"], dtype=float)
        ax.scatter(a, np.full(len(a), i), s=70, color=SERIES[0], alpha=0.35, linewidths=0,
                   label="one tuning sample" if i == 0 else None)
        ax.scatter([tuning[enc]["consensus"]], [i], s=110, facecolors="none", edgecolors=INK, linewidths=1.4,
                   label="value used (median)" if i == 0 else None)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(-0.05, 1.05)
    ax.set_xlabel("α (weight on dense)", color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def forest(
    rows: Sequence[tuple[str, float, float, float, float]],
    title: str,
    xlabel: str,
    path: str | Path | None = None,
):
    """Forest plot. ``rows`` = (label, difference, ci_low, ci_high, holm_adjusted_p); line at 0 = no difference."""
    import matplotlib.pyplot as plt

    use_serif()
    n = len(rows)
    fig, ax = plt.subplots(figsize=(7.4, 0.36 * n + 1.5))
    for i, (label, d, lo, hi, p) in enumerate(rows):
        sig = p < 0.05
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=SERIES[0] if sig else MUTED,
                    ecolor=SERIES[0] if sig else MUTED, elinewidth=1.2, capsize=2, markersize=5)
        ax.annotate(f"p(Holm) = {p:.3f}", (1.0, i), xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=INK)
    ax.axvline(0, color=INK, linewidth=0.9)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
