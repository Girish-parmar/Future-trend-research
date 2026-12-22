"""Charts for the research report (matplotlib, saved as PNG)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import drawdown  # noqa: E402

BLUE, ORANGE, GREY, RED = "#2a6fdb", "#e8833a", "#8a8f98", "#c43d3d"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def equity_and_drawdown(net: pd.Series, gross: pd.Series, oos: pd.Series | None, path: str, title: str):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(gross.cumsum() * 100, color=GREY, lw=1, label="Gross (no costs)")
    ax1.plot(net.cumsum() * 100, color=BLUE, lw=1.4, label="Net of costs, fixed 16/64")
    if oos is not None:
        ax1.plot(oos.cumsum() * 100 + net.cumsum().reindex(oos.index).iloc[0] * 100,
                 color=ORANGE, lw=1.4, label="Walk-forward out-of-sample")
    ax1.set_ylabel("Cumulative P&L, % of capital")
    ax1.set_title(title)
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.3)
    dd = drawdown(oos if oos is not None else net) * 100
    ax2.fill_between(dd.index, dd, 0, color=RED, alpha=0.4)
    ax2.set_ylabel("Drawdown %\n(" + ("walk-forward" if oos is not None else "net") + ")")
    ax2.grid(alpha=0.3)
    _save(fig, path)


def sharpe_heatmap(grid: pd.DataFrame, path: str, title: str):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    lim = max(abs(np.nanmin(grid.values)), abs(np.nanmax(grid.values)), 0.1)
    im = ax.imshow(grid.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(grid.shape[1]), [f"x{c}" for c in grid.columns])
    ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.set_xlabel("Slow span = fast span x")
    ax.set_ylabel("Fast EWMA span (days)")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, label="Net Sharpe")
    ax.set_title(title)
    _save(fig, path)


def walk_forward_bars(folds: pd.DataFrame, path: str, title: str):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(folds))
    ax.bar(x - 0.2, folds["train_sharpe"], 0.4, color=GREY, label="Best in-sample (train) Sharpe")
    ax.bar(x + 0.2, folds["test_sharpe"], 0.4, color=ORANGE, label="Same params, next year (test)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, folds["test_year"])
    ax.set_ylabel("Sharpe")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.3, axis="y")
    _save(fig, path)


def mc_drawdown_hist(mc: pd.DataFrame, actual_dd: float, path: str, title: str):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(mc["max_drawdown"] * 100, bins=50, color=BLUE, alpha=0.75)
    ax.axvline(actual_dd * 100, color=RED, lw=2, label=f"Actual path: {actual_dd * 100:.1f}%")
    p5 = mc["max_drawdown"].quantile(0.05) * 100
    ax.axvline(p5, color="black", ls="--", label=f"5% worst case: {p5:.1f}%")
    ax.set_xlabel("Maximum drawdown, % of capital")
    ax.set_ylabel("Simulations")
    ax.set_title(title)
    ax.legend(frameon=False)
    _save(fig, path)


def cost_sensitivity(table: pd.DataFrame, path: str, title: str):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(table["slippage_ticks"], table["sharpe"], marker="o", color=BLUE)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Slippage per side (ticks)")
    ax.set_ylabel("Net Sharpe")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    _save(fig, path)
