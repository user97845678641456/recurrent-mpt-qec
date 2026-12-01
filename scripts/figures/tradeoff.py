"""End-to-end throughput versus logical failure on a local workstation."""
import json

from matplotlib.ticker import FuncFormatter, NullFormatter

from intervals import failure_interval
from style import DOUBLE, PALETTE, encoding, panel, subplots


def decoder_tradeoff(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    fig, axes = subplots(DOUBLE, 82, 1, 2)
    mapping = {
        "mpt_osd0": "mpt", "mpt_cs8": "mpt", "bp_cs8": "spa_cs8",
        "bp_cs60": "spa_cs60", "relay_bp": "relay_bp", "tesseract": "tesseract",
    }
    for ax, letter, code, title in zip(
        axes, "ab", ("bb144", "hgp52"), ("BB144, $p=0.003$", "HGP52, $p=0.001$")
    ):
        result = data[code]
        for decoder, key in mapping.items():
            row = result["decoders"][decoder]
            rate, low, high = failure_interval(row["failures"], result["shots"], "fixed_frames")
            settings = encoding(key)
            if decoder == "mpt_osd0":
                settings.update(label="MPT + OSD0", color=PALETTE["sky"], marker="v")
            settings.update(linestyle="none", markersize=4.5)
            ax.errorbar(row["seconds"] * 1e6 / result["shots"], rate,
                        yerr=[[rate - low], [high - rate]], **settings)
        ax.set(xscale="log", yscale="log", xlabel="Amortized decoding time (µs/frame)")
        if code == "bb144":
            ax.set(xticks=[1000, 1500, 2000, 3000], yticks=[.0001, .0003, .001, .003])
        else:
            ax.set(xticks=[20, 40, 80, 160], yticks=[.004, .006, .008, .01])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100*y:g}%"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("Logical frame failure rate")
        panel(ax, letter, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center")
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.27, top=0.89, wspace=0.44)
    return fig
