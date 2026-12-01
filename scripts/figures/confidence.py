"""Plot the error rate among the most confident fault decisions."""
import json

import numpy as np
from matplotlib.ticker import FuncFormatter

from style import DOUBLE, encoding, panel, subplots


def confidence_retention(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    fig, axes = subplots(DOUBLE, 67, 1, 2, sharey=True)
    for ax, letter, code, title in zip(
        axes, "ab", ("bb72_r6", "bb144"), ("BB72", "BB144")
    ):
        row = data[code]
        t = np.array(row["fixed"])
        for key, label in (("mpt", "MPT"), ("spa_cs8", "Sum-product BP")):
            rate = np.asarray(row["errors"][key]) / (row["shots"] * t)
            style = encoding(key)
            style["label"] = label
            ax.plot(t, rate, markevery=12, **style)
        ax.set(xscale="log", xlabel="Number of fixed bits, $t$")
        ax.set_yscale("symlog", linthresh=1e-5)
        ax.set_yticks([0, 1e-5, 1e-4, 1e-3, 1e-2])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100*y:g}%"))
        panel(ax, letter, title)
    axes[0].set_ylabel("Fixed-bit hard-decision error rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.28, top=0.88, wspace=0.16)
    return fig
