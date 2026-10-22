"""Shared chart style for every presentation figure (one palette, one font,
300 dpi, 16:9-friendly sizes). Palette = the first three slots of a
validated categorical palette (colour-blind safe for all pairs), plus a
neutral grey for baselines; text never uses series colours."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]          # project root
OUT = ROOT / "presentation" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e2dd"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # categorical slots 1-3
GREY = "#9a9893"                                         # baselines / reference
LIGHT_BLUE = "#9ec5f4"                                   # sequential step for "pending"/secondary

FAMILY_COLOR = {"neural_net": BLUE, "boosted_trees": ORANGE, "adaboost": AQUA, "baseline": GREY}
FAMILY_LABEL = {"neural_net": "Neural networks", "boosted_trees": "Boosted trees",
                "adaboost": "AdaBoost", "baseline": "Baselines"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 16, "axes.titleweight": "bold",
    "axes.labelsize": 13, "axes.labelcolor": INK_2, "axes.edgecolor": GRID, "axes.titlecolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 12, "text.color": INK,
})


def save(fig, name):
    fig.tight_layout()
    path = OUT / name
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  wrote assets/{name}")
    return path
