"""Physical canvas sizes and shared Okabe–Ito encodings."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SINGLE = 89
DOUBLE = 183
PALETTE = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
SERIES = {
    "mpt": ("MPT + CS8", "blue", "o", "-"),
    "relay_bp": ("Relay-BP", "green", "s", "--"),
    "spa_cs8": ("SPA + CS8", "orange", "^", ":"),
    "spa_cs60": ("SPA + CS60", "purple", "D", "-."),
    "tesseract": ("Tesseract short-beam", "vermillion", "P", "--"),
    "none": ("No edges", "black", "x", ":"),
    "typed": ("Same/cross type", "orange", "^", "--"),
    "no_recurrence": ("No recurrence", "purple", "D", "--"),
    "mpt_inference": ("MPT inference", "blue", "o", "-"),
    "cs8": ("CS8 search", "black", "v", "-"),
}


def activate():
    plt.style.use(Path(__file__).with_name("paper.mplstyle"))


def subplots(width, height, *args, **kwargs):
    return plt.subplots(*args, figsize=(width / 25.4, height / 25.4), **kwargs)


def encoding(key):
    label, color, marker, linestyle = SERIES[key]
    style = dict(label=label, color=PALETTE[color], marker=marker, linestyle=linestyle)
    if key == "spa_cs8":
        style.update(markerfacecolor="none", markersize=5.5, zorder=4)
    if key == "tesseract":
        style["markerfacecolor"] = "none"
    return style


def panel(ax, letter, title):
    ax.set_title(title, loc="left")
    ax.text(-0.10, 1.035, letter, transform=ax.transAxes,
            va="bottom", ha="right", fontweight="bold", fontsize=8)


def save(fig, out, name):
    """Keep the full canvas so the exported column width stays exact."""
    for extension in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{extension}", dpi=600)
    plt.close(fig)
