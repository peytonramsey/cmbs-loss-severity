"""Build the descriptive figures in reports/figures/ from the raw data.

These charts describe the data only; no model is fit here. Model results
(R-squared, predicted-vs-true plots) come from the saved outputs of
notebooks/02-severity-modeling.ipynb; see scripts/export_notebook_figures.py.

Usage:
    python scripts/make_figures.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from cmbs_severity import GROUP_MIXED, GROUP_NON_OFFICE, GROUP_OFFICE, load_merged
from cmbs_severity.plotting import ACCENT, NEUTRAL, TEXT, TEXT_MUTED, apply_style, save

MIN_TYPE_COUNT = 100  # property types with fewer loans are left out of the by-type chart

PROPTYPE_NAMES = {
    "RT": "Retail",
    "MF": "Multifamily",
    "OF": "Office",
    "LO": "Lodging",
    "IN": "Industrial",
    "SS": "Self storage",
    "MU": "Mixed use",
    "MH": "Manufactured housing",
    "CH": "Cooperative housing",
    "OT": "Other",
}


def mean_ci(s: pd.Series) -> tuple[float, float, int]:
    """Return (mean, half-width of a normal-approximation 95% CI, n)."""
    n = int(s.size)
    return float(s.mean()), float(1.96 * s.std(ddof=1) / np.sqrt(n)), n


def fig_severity_by_group(df: pd.DataFrame) -> None:
    """Hero chart: mean severity for Office, Mixed-Use w/ Office and Non-Office."""
    order = [GROUP_OFFICE, GROUP_MIXED, GROUP_NON_OFFICE]
    stats = [mean_ci(df.loc[df["group"] == g, "severity"]) for g in order]
    means = [m for m, _, _ in stats]
    errs = [e for _, e, _ in stats]
    colors = [ACCENT if g == GROUP_OFFICE else NEUTRAL for g in order]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(order))[::-1]
    ax.barh(
        y,
        means,
        height=0.55,
        color=colors,
        xerr=errs,
        error_kw={"ecolor": TEXT_MUTED, "elinewidth": 1.2, "capsize": 4},
    )
    for yi, (m, e, n) in zip(y, stats, strict=True):
        ax.text(m + e + 0.003, yi, f"{m:.2%}   (n = {n:,})", va="center", color=TEXT, fontsize=11)
    ax.set_yticks(y, order)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, max(means) * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean loss severity (share of loan balance)")
    ratio = means[0] / means[2]
    ax.set_title(f"Office loans lose {ratio:.2f}x as much as non-office loans, on average")
    fig.text(
        0.01,
        -0.04,
        "Error bars: 95% confidence interval (normal approximation).",
        color=TEXT_MUTED,
        fontsize=9,
    )
    save(fig, "severity_by_group")


def fig_severity_distribution(df: pd.DataFrame) -> None:
    """Histogram of non-zero severities, annotated with the zero share."""
    zero_share = (df["severity"] == 0).mean()
    nonzero = df.loc[df["severity"] > 0, "severity"]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(nonzero, bins=40, range=(0, 1), color=ACCENT, edgecolor="white", linewidth=1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Loss severity (loans with a loss only)")
    ax.set_ylabel("Number of loans")
    ax.set_title(f"{zero_share:.0%} of loans have zero severity; the rest spread across 0-100%")
    ax.text(
        0.98,
        0.92,
        f"Zero severity: {(df['severity'] == 0).sum():,} loans ({zero_share:.1%})\n"
        f"Non-zero severity: {nonzero.size:,} loans",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=TEXT,
        fontsize=10,
    )
    save(fig, "severity_distribution")


def fig_severity_by_proptype(df: pd.DataFrame) -> None:
    """Mean severity for each detailed property type, office highlighted."""
    g = df.groupby("cssaproptype")["severity"].agg(["mean", "size"])
    g = g[g["size"] >= MIN_TYPE_COUNT].sort_values("mean")
    labels = [
        f"{PROPTYPE_NAMES.get(c, c)}  (n = {n:,})" for c, n in zip(g.index, g["size"], strict=True)
    ]
    colors = [ACCENT if c == "OF" else NEUTRAL for c in g.index]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, g["mean"], height=0.6, color=colors)
    for i, m in enumerate(g["mean"]):
        ax.text(m + 0.002, i, f"{m:.1%}", va="center", color=TEXT, fontsize=10)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, g["mean"].max() * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean loss severity")
    ax.set_title("Mean severity by property type")
    fig.text(
        0.01,
        -0.03,
        f"Types with fewer than {MIN_TYPE_COUNT} loans are not shown.",
        color=TEXT_MUTED,
        fontsize=9,
    )
    save(fig, "severity_by_property_type")


def fig_severity_by_vintage(df: pd.DataFrame) -> None:
    """Mean severity by decade the building was built."""
    bins = [0, 1950, 1960, 1970, 1980, 1990, 2000, 2010, 2030]
    names = ["pre-1950", "1950s", "1960s", "1970s", "1980s", "1990s", "2000s", "2010s"]
    d = df.dropna(subset=["year_built"]).copy()
    d["decade"] = pd.cut(d["year_built"], bins=bins, labels=names, right=False)
    g = d.groupby("decade", observed=False)["severity"].agg(["mean", "size"])

    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(g))
    ax.bar(x, g["mean"], width=0.6, color=ACCENT)
    for xi, m in zip(x, g["mean"], strict=True):
        ax.text(xi, m + 0.002, f"{m:.1%}", ha="center", color=TEXT, fontsize=10)
    ax.set_xticks(x, [f"{d}\nn={n:,}" for d, n in zip(names, g["size"], strict=True)])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, g["mean"].max() * 1.2)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Mean loss severity")
    ax.set_xlabel("Decade built")
    ax.set_title("Mean severity by building vintage")
    save(fig, "severity_by_vintage")


def main() -> None:
    """Build every descriptive figure."""
    apply_style()
    df = load_merged()
    fig_severity_by_group(df)
    fig_severity_distribution(df)
    fig_severity_by_proptype(df)
    fig_severity_by_vintage(df)
    print("Wrote descriptive figures to reports/figures/")


if __name__ == "__main__":
    main()
