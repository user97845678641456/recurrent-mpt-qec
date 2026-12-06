"""Plot fixed-frame paired HGP decoder benchmarks."""
import json

import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

from intervals import failure_interval
from style import DOUBLE, encoding, panel, subplots


def hgp_noise_sweep(data_path):
    data = json.loads(data_path.read_text(encoding="utf-8"))
    figure, axes = subplots(DOUBLE, 74, 1, 2, sharey=True)
    for ax, letter, code, title in zip(
        axes, ("a", "b"), ("hgp52", "hgp65"), ("HGP52 [[52, 4, 4]]", "HGP65 [[65, 9, 4]]")
    ):
        panel(ax, letter, title)
        points = data[code]
        noise = np.array([row["p"] for row in points]) * 100
        for decoder in ("mpt", "tesseract", "relay_bp"):
            rate, low, high = np.array([
                failure_interval(row["failures"][decoder], row["shots"], "fixed_frames")
                for row in points
            ]).T
            ax.errorbar(noise, rate, yerr=[rate - low, high - rate], **encoding(decoder))
        ax.set_yscale("log")
        ax.set_xticks(noise, ["0.05", "0.10", "0.15", "0.20"])
        ax.set_xlabel("Physical error rate, $p$ (%)")
        ax.set_xlim(0.04, 0.21)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("Logical frame failure rate")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.51, 0.0))
    figure.subplots_adjust(left=0.115, right=0.985, bottom=0.23, top=0.88, wspace=0.18)
    return figure


def hgp225_noise_sweep(data_path):
    """Draw the four fixed-shot HGP225 points."""
    data = json.loads(data_path.read_text(encoding="utf-8"))
    fig, axes = subplots(DOUBLE, 72, 1, 1)
    ax = axes
    noise = [100 * point["p"] for point in data]
    for decoder in ("mpt", "tesseract"):
        rate, low, high = np.asarray([
            failure_interval(point["failures"][decoder], point["shots"], "fixed_frames")
            for point in data
        ]).T
        ax.errorbar(noise, rate, yerr=[rate-low, high-rate], **encoding(decoder))
    ax.set(yscale="log", xlabel="Physical error rate, $p$ (%)",
           ylabel="Logical frame failure rate", xticks=noise)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100*y:g}%"))
    ax.legend()
    fig.subplots_adjust(left=.14, right=.97, bottom=.20, top=.95)
    return fig
