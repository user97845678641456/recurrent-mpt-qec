"""Render completed experimental records without changing their ordinates."""
import json

import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter

from intervals import failure_interval
from style import DOUBLE, PALETTE, encoding, panel, subplots

METHODS = ("mpt", "relay_bp", "spa_cs8", "spa_cs60", "tesseract")
CODES = {"bb72_r6": "BB72, 6 noisy rounds", "bb144": "BB144, 12 noisy rounds"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sweep_rows(folder, code, target=1000):
    rows = {}
    for path in sorted(folder.glob(f"{code}_*/progress.json")):
        p = float(path.parent.name.removeprefix(f"{code}_"))
        if not 0 < p < 1 or p in rows:
            raise ValueError(f"Invalid or duplicate noise point in {path}")
        run = read_json(path)
        if any(key not in run or run[key]["failures"] != target for key in METHODS):
            print(f"Skipping incomplete noise point: {path}")
            rows[p] = {}
            continue
        rows[p] = {}
        for key in METHODS:
            row = run[key]
            estimate = failure_interval(row["failures"], row["frames"], "fixed_failures")
            if not np.isclose(row["rate"], estimate[0], rtol=1e-10, atol=0):
                raise ValueError(f"Reported failure rate disagrees with counts: {path}, {key}")
            rows[p][key] = estimate
    if not any(rows.values()):
        raise ValueError(f"No complete sweep data for {code} in {folder}")
    return dict(sorted(rows.items()))


def errorbars(ax, x, estimates, key, *, connected=True, **kwargs):
    rate, lo, hi = np.asarray(estimates).T
    style = encoding(key)
    if not connected:
        style["linestyle"] = "none"
    return ax.errorbar(x, rate, yerr=[rate-lo, hi-rate], **style, **kwargs)


def noise_sweep(sweep, comparison):
    fig, axes = subplots(DOUBLE, 77, 1, 2, sharey=True)
    for ax, (code, title), letter in zip(axes, CODES.items(), "ab"):
        if code == "bb144":
            paired = sorted((float(p), row["common_prefix"]["tesseract"])
                            for p, row in comparison["noise_points"].items())
            x = 100 * np.array([p for p, _ in paired])
            for key, field in (("mpt", "new_failures"), ("tesseract", "baseline_failures")):
                ax.plot(x, [row[field] / row["frames"] for _, row in paired], **encoding(key))
            ax.set(yscale="log", xticks=x, xlabel="Circuit noise parameter $p$ (%)")
            ax.yaxis.set_major_locator(LogLocator(base=10))
            panel(ax, letter, title)
            continue
        rows = sweep[code]
        x = 100 * np.array(list(rows))
        for key in METHODS:
            estimates = [row.get(key, (np.nan,)*3) for row in rows.values()]
            errorbars(ax, x, estimates, key)
        ax.set(yscale="log", xticks=x, xlabel="Circuit noise parameter $p$ (%)")
        ax.yaxis.set_major_locator(LogLocator(base=10))
        panel(ax, letter, title)
    axes[0].set_ylabel("Logical block failure probability")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5)
    fig.subplots_adjust(top=0.81, bottom=0.18, wspace=0.22)
    return fig


def ablation(data):
    fig, axes = subplots(DOUBLE, 70, 1, 3)
    variants = {"none": "No edges", "mpt": "Unified", "typed": "Typed"}
    edge_runs = {"none": "none", "mpt": "unified", "typed": "typed"}
    for i, (key, folder) in enumerate(edge_runs.items()):
        run = data / "edges" / folder
        outcome = read_json(run / "early_results.json")
        best = min(read_json(run / "history.json"), key=lambda row: row["score"])
        if outcome["shots"] != 50000 or best["samples"] != 3_000_000:
            raise ValueError(f"Ablation protocol changed in {run}")
        estimate = failure_interval(outcome["fail96"], outcome["shots"], "fixed_frames")
        errorbars(axes[0], [i], [100*np.array(estimate)], key, connected=False)
        style = encoding(key)
        axes[1].plot(i, best["validation"]["0.005"], color=style["color"],
                     marker=style["marker"], linestyle="none")
    for ax in axes[:2]:
        ax.set(xticks=range(3), xticklabels=list(variants.values()), xlim=(-0.45, 2.45))
    rec = read_json(data / "recurrence_ablation.json")
    if (rec["shots"], rec["noise"], rec["rounds"]) != (50000, 0.005, 12):
        raise ValueError("Recurrence ablation protocol changed")
    for i, (field, key) in enumerate((("no_recurrence_fail", "no_recurrence"),
                                      ("recurrent_fail", "mpt"))):
        estimate = failure_interval(rec[field], rec["shots"], "fixed_frames")
        errorbars(axes[2], [i], [100*np.array(estimate)], key, connected=False)
    axes[2].set(xticks=[0, 1], xticklabels=["No recurrence", "Recurrent"], xlim=(-0.5, 1.5))
    axes[0].set_ylabel("Logical block failure (%)")
    axes[1].set_ylabel("Normalized validation BCE")
    axes[2].set_ylabel("Logical block failure (%)")
    for ax, letter, title in zip(axes, "abc", ("Edge ablation", "Validation loss", "Recurrence ablation")):
        panel(ax, letter, title)
    fig.subplots_adjust(left=0.09, right=0.98, wspace=0.47)
    return fig


def validation_loss(data):
    log = read_json(data / "validation_history.json")
    fig, axes = subplots(DOUBLE, 72, 1, 2, sharey=True)
    bb72 = log["BB72 / 4 MPT blocks"]["local"]
    bb144 = log["BB144 / 6 MPT blocks"]
    local = bb144["local"]
    first = next(i for i in range(1, len(local))
                 if local[i]["samples"] == local[i-1]["samples"] == 3_000_000)
    second = next(i for i, row in enumerate(local) if row["samples"] > 10_000_000)
    final = read_json(data / "bb144_100m_validation.json")
    stages_144 = [local[:first], local[first:second], local[second:], bb144["ascend"], final]
    grouped = ([bb72], stages_144)
    for ax, letter, title, stages in zip(axes, "ab", ("BB72, 4 MPT blocks", "BB144, 6 MPT blocks"), grouped):
        for i, stage in enumerate(stages):
            x = [row["samples"] / 1e6 for row in stage]
            for key, values, style, label in (
                ("blue", [row["validation"]["0.005"] for row in stage], "-", "$p=0.005$"),
                ("green", [np.mean([row["validation"][p] for p in ("0.003", "0.004", "0.005", "0.006")])
                           for row in stage], "--", "Mean over four noise levels"),
            ):
                ax.plot(x, values, color=PALETTE[key], linestyle=style,
                        marker="o" if len(stage) == 1 else None,
                        label=label if i == 0 else None)
        ax.set_xlabel("Training samples (millions)")
        panel(ax, letter, title)
    for x in (3, 10, 18.500032):
        axes[1].axvline(x, linestyle=":", color="0.4", linewidth=0.65, zorder=0)
    axes[1].set_xticks([0, 20, 40, 60, 80, 100])
    axes[0].set_ylabel("Normalized validation BCE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2)
    fig.subplots_adjust(top=0.81, wspace=0.22)
    return fig


def throughput_and_failure(data, sweep):
    timing = read_json(data / "throughput.json")
    fig, (speed, accuracy) = subplots(DOUBLE, 67, 1, 2, gridspec_kw={"width_ratios": [1, 1.12]})
    labels = []
    for i, row in enumerate(timing["measurements"]):
        style = encoding(row["stage"])
        labels.append(f'{style["label"]}\n{row["device"]}\n{row["condition"]}')
        value = row["frames_per_second"]
        speed.plot(value, i, color=style["color"], marker=style["marker"])
        speed.hlines(i, 0, value, color=style["color"], linewidth=0.75)
        speed.annotate(f"{value:,}", (value, i), xytext=(5, 0),
                       textcoords="offset points", va="center")
    speed.set(yticks=range(len(labels)), yticklabels=labels,
              xlabel="Measured throughput (windows/s)", xlim=(0, 2800), ylim=(1.45, -0.45))
    methods = sweep[timing["code"]][0.005]
    for i, key in enumerate(METHODS):
        value, lo, hi = np.asarray(methods[key]) * 100
        style = encoding(key) | {"linestyle": "none"}
        accuracy.errorbar(value, i, xerr=[[value-lo], [hi-value]], **style)
    accuracy.set(yticks=range(len(METHODS)), yticklabels=[encoding(key)["label"] for key in METHODS],
                 xlabel="Logical block failure (%)", ylim=(4.5, -0.5), xscale="log")
    accuracy.set_xticks([2, 3, 5, 10], ["2", "3", "5", "10"])
    accuracy.xaxis.set_minor_formatter(NullFormatter())
    panel(speed, "a", "Batch throughput by stage")
    panel(accuracy, "b", "BB144 at $p=0.005$")
    fig.subplots_adjust(left=0.17, right=0.98, wspace=0.85, bottom=0.18, top=0.84)
    return fig
