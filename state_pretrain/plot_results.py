"""Render article figures from the StateMTM experiment JSON files."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
COLORS = ("#315e8a", "#d47338", "#2d8b75", "#85579b", "#62686e")
STAGES = ("Before pre-training", "After pre-training")
ETTH1_ABLATIONS = {
    "Full": "ETTh1_mode2_full",
    "Reconstruction only": "ETTh1_mode2_rec_only",
    "Consistency only": "ETTh1_mode2_con_only",
    "No lag bias": "ETTh1_mode2_no_lag_bias",
    "No top-k": "ETTh1_mode2_no_topk",
}
ELECTRICITY_VARIANTS = {
    "top_k=8": "r4_electricity_mode2_full",
    "no_topk": "r4_electricity_mode2_no_topk",
    "top_k_ratio=0.20": "r5_electricity_prop_topk",
}
CLASSIFICATION_RUNS = {
    "Random Init": "rand",
    "Mode 1": "mode1",
    "Mode 2": "mode2",
    "Mode 2 +\nShared-Private": "mode2_sp",
}


def read_result(directory, name):
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))


def grouped_bars(ax, labels, series, value_format):
    x = np.arange(len(labels))
    for offset, (label, values), color in zip((-0.19, 0.19), series, COLORS):
        bars = ax.bar(x + offset, values, width=0.36, color=color, label=label)
        ax.bar_label(bars, fmt=value_format, fontsize=8, padding=3)
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.22)


def interpretability(results):
    data = read_result(results, "r3_interpretability")
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), layout="constrained")
    pairs = ("trend_seasonal", "trend_frequency", "seasonal_frequency")
    labels = ("Trend / Seasonal", "Trend / Frequency", "Seasonal / Frequency")
    stage_keys = ("before", "after")
    for ax, name, title in zip(axes[:, 0], ("synthetic", "ETTh1"), ("Synthetic", "ETTh1")):
        series = [
            (label, [data[name][stage]["feature_cosine"][pair] for pair in pairs])
            for label, stage in zip(STAGES, stage_keys)
        ]
        grouped_bars(ax, labels, series, "%.2f")
        ax.set(title=title, ylabel="Cross-feature cosine similarity", ylim=(-0.65, 1.1))
        ax.axhline(0, color="#62686e", linewidth=0.7)
    axes[0, 0].legend(loc="lower left")

    ett = data["ETTh1"]
    offsets = np.asarray(ett["offsets_patches"])
    weights = [np.asarray(ett[stage]["global_attention_channel_by_offset"]) for stage in stage_keys]
    vmax = max(matrix.max() for matrix in weights)
    for ax, label, matrix in zip(axes[:, 1], STAGES, weights):
        mesh = ax.pcolormesh(offsets, np.arange(len(ett["channels"])), matrix,
                             cmap="viridis", vmin=0, vmax=vmax, shading="nearest")
        ax.set(title=f"ETTh1 attention · {label}", xlabel="Key offset from query (patches)")
        ax.set_yticks(range(len(ett["channels"])), ett["channels"])
        ax.invert_yaxis()
    fig.colorbar(mesh, ax=axes[:, 1], label="Mean attention weight")
    return fig


def classification(results):
    names = ("BasicMotions", "NATOPS")
    data = {
        dataset: [
            read_result(results, f"r5_cls_{dataset}_{run}")["metrics"]["test"]
            for run in CLASSIFICATION_RUNS.values()
        ]
        for dataset in names
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained", sharey=True)
    for ax, dataset in zip(axes, names):
        series = [
            (label, [100 * run[key] for run in data[dataset]])
            for key, label in (("accuracy", "Accuracy"), ("f1", "Macro F1"))
        ]
        grouped_bars(ax, list(CLASSIFICATION_RUNS), series, "%.1f")
        ax.set(title=dataset, ylim=(0, 108), yticks=np.arange(0, 101, 20))
    axes[0].set_ylabel("Test score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2)
    return fig


def forecasting(results):
    ett = {label: read_result(results, run)["horizons"] for label, run in ETTH1_ABLATIONS.items()}
    electricity = {
        label: read_result(results, run)["average"]["test"]
        for label, run in ELECTRICITY_VARIANTS.items()
    }
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.3), layout="constrained", width_ratios=(1.35, 1))
    for (ax, ax_electricity), metric in zip(axes, ("mse", "mae")):
        for (label, horizons), color, marker in zip(ett.items(), COLORS, ("o", "s", "^", "D", "P")):
            keys = sorted(horizons, key=int)
            ax.plot(range(len(keys)), [horizons[h]["test"][metric] for h in keys],
                    marker=marker, markersize=4, label=label, color=color)
        ax.set(xlabel="Forecast horizon", ylabel=f"Test {metric.upper()}")
        ax.set_xticks(range(len(keys)), keys)
        ax.grid(axis="y", alpha=0.22)

        for index, ((_, scores), color) in enumerate(zip(electricity.items(), COLORS)):
            value = scores[metric]
            ax_electricity.scatter(value, index, color=color, s=34)
            ax_electricity.annotate(f"{value:.5f}", (value, index), xytext=(8, 0),
                                    textcoords="offset points", va="center", fontsize=8)
        ax_electricity.set_yticks(range(len(electricity)), list(electricity))
        ax_electricity.set(xlabel=f"Average test {metric.upper()}", ylim=(len(electricity) - 0.5, -0.5))
        ax_electricity.margins(x=0.4)
        ax_electricity.grid(axis="x", alpha=0.22)
    axes[0, 0].set_title("ETTh1 Mode 2 ablations")
    axes[0, 1].set_title("Electricity sparsity")
    axes[0, 0].legend(loc="upper left", ncol=2, fontsize=8)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", type=Path, default=PROJECT / "results")
    parser.add_argument("--out_dir", type=Path, default=PROJECT.parent / "Article_MD" / "figures")
    args = parser.parse_args(argv)
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "font.size": 10,
    })
    for filename, plot in (
        ("fig1_interpretability.png", interpretability),
        ("fig2_classification.png", classification),
        ("fig3_forecasting_ablations.png", forecasting),
    ):
        try:
            fig = plot(args.results_dir)
        except FileNotFoundError as error:
            print(f"Skipping {filename} (missing {error.filename})")
            continue
        try:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.out_dir / filename, dpi=300)
        finally:
            plt.close(fig)
        print(f"Saved {args.out_dir / filename}")


if __name__ == "__main__":
    main()
