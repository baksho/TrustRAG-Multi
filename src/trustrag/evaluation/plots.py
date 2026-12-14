"""Result figures (matplotlib). Every bar carries its value label and a 95% CI.

Colors: validated two-slot categorical palette (blue, orange). The orange is
below 3:1 contrast on white, so values are always printed next to the bars
and every figure has a table counterpart in the notebook.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .retrieval_metrics import bootstrap_mean_ci  # noqa: F401  (re-export)

SERIES = ("#257de0", "#f47230")
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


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

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(alphas, values, color=SERIES[0], linewidth=2, marker="o", markersize=5)
    bi = int(np.argmin(np.abs(np.asarray(alphas) - best)))
    ax.annotate(f"best α = {best:.2f}\n{metric} = {values[bi]:.3f}", (alphas[bi], values[bi]),
                textcoords="offset points", xytext=(8, -28), fontsize=8, color=INK)
    ax.set_xlabel("α (weight on dense)", color=INK)
    ax.set_ylabel(metric, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(color=GRID, linewidth=0.8)
    _style(ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
