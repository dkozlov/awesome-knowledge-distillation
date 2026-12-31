"""Run python3 scripts/plot_papers.py with Matplotlib installed to refresh the README chart."""

import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]


def papers_by_year(readme):
    papers = readme.split("\nPapers\n------\n", 1)[1].split("\n***\n", 1)[0]
    counts = Counter()
    for line in papers.splitlines():
        if not line.startswith("- ["):
            continue
        # Only the final field gives the publication year. Workshop names can follow it.
        year = re.search(r"\b(?:19|20)\d{2}\b", line.rsplit(", ", 1)[-1])
        if not year:
            raise ValueError(f"Missing publication year in {line}")
        counts[int(year.group())] += 1
    return counts


def plot(counts):
    years = range(min(counts), max(counts) + 1)
    fig, ax = plt.subplots(figsize=(12, 4.2), dpi=160)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.74, bottom=0.12)
    fig.text(0.03, 0.87, "Papers by publication year", size=18, weight="bold", color="#173348")
    fig.text(0.03, 0.79, f"{sum(counts.values())} entries in this bibliography, including historical precursors",
             size=11, color="#455e70")

    bars = ax.bar(years, [counts[y] for y in years], width=0.72, color="#097d79")
    ax.bar_label(bars, padding=3, fontsize=9, color="#173348")
    ax.set_xlim(years.start - 0.6, years.stop - 0.4)
    ax.set_ylim(0, max(counts.values()) * 1.12)
    ax.set_xticks(years[::2])
    ax.set_xticks(years, minor=True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.tick_params(colors="#455e70", labelsize=9)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", which="both", color="#9ab0bc", pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe4e9")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#9ab0bc")
    fig.savefig(ROOT / "papers-by-year.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(papers_by_year((ROOT / "README.md").read_text(encoding="utf-8")))
