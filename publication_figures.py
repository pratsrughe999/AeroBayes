from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/final_statistics"
OUTPUT = ROOT / "results/publication_figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = [f"B{i}" for i in range(11)]

MONTHS = ["january", "february", "july"]

TEST = ["february", "july"]

PM = r"$\mu$g m$^{-3}$"

COLORS = {
    "B0": "#808080",
    "B2": "#D55E00",
    "B5": "#0072B2",
    "B7": "#CC79A7",
    "B8": "#E69F00",
    "B10": "#009E73",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


mae = pd.read_csv(
    SOURCE / "three_month_MAE.csv"
)

scenario = pd.read_csv(
    SOURCE / "scenario_MAE.csv"
)

intervals = pd.read_csv(
    SOURCE / "interval_summary.csv"
)

primary = pd.read_csv(
    SOURCE / "primary_7day_comparisons.csv"
)

boot = pd.read_csv(
    SOURCE / "block_bootstrap.csv"
)

folds = pd.read_csv(
    SOURCE / "fold_sensitivity.csv"
)


def save(fig, name):

    for ext in ["png", "pdf"]:

        fig.savefig(
            OUTPUT / f"{name}.{ext}",
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)

    print("Saved:", name)


# ===============================================
# FIGURE 1: ALL MODEL PERFORMANCE
# ===============================================

def figure1():

    matrix = mae.pivot(
        index="model",
        columns="month",
        values="MAE"
    )

    matrix = matrix.reindex(
        index=MODELS,
        columns=MONTHS
    )

    assert np.isfinite(
        matrix.to_numpy()
    ).all()

    fig, ax = plt.subplots(
        figsize=(6.2, 6.0),
        layout="constrained"
    )

    im = ax.imshow(
        matrix,
        cmap="Blues",
        aspect="auto",
        vmin=0
    )

    ax.set_xticks(
        range(3),
        [
            "January\nDevelopment",
            "February\nTemporal",
            "July\nSeasonal"
        ]
    )

    ax.set_yticks(
        range(11),
        MODELS
    )

    for i in range(11):

        for j in range(3):

            value = matrix.iloc[i, j]

            color = (
                "white"
                if im.norm(value) > 0.55
                else "#18242E"
            )

            ax.text(
                j,
                i,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=color,
                fontweight=(
                    "bold"
                    if i == 10
                    else "normal"
                )
            )

    ax.add_patch(
        Rectangle(
            (-0.49, 9.51),
            2.98,
            0.98,
            fill=False,
            edgecolor=COLORS["B10"],
            linewidth=2
        )
    )

    ax.tick_params(length=0)

    fig.colorbar(
        im,
        ax=ax,
        label=f"MAE ({PM})",
        shrink=0.75
    )

    ax.set_title(
        "Model performance across development "
        "and validation months"
    )

    save(
        fig,
        "figure_01_model_performance"
    )


# ===============================================
# FIGURE 2: NOISE AND STATION ROBUSTNESS
# ===============================================

def figure2():

    selected = [
        "B0",
        "B2",
        "B5",
        "B7",
        "B8",
        "B10"
    ]

    markers = [
        "o", "s", "^", "D", "v", "P"
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12, 6.5),
        sharex=True,
        sharey=True
    )

    counts = [5, 10, 15, 21]

    for i, month in enumerate(TEST):

        for j, noise in enumerate([0, 2, 5]):

            ax = axes[i, j]

            g = scenario[
                (scenario.month == month)
                & (scenario.noise == noise)
            ]

            for model, marker in zip(
                selected,
                markers
            ):

                values = (
                    g[g.model == model]
                    .set_index("stations")
                    .reindex(counts)
                )

                assert np.isfinite(
                    values.MAE
                ).all()

                ax.plot(
                    counts,
                    values.MAE,
                    marker=marker,
                    color=COLORS[model],
                    label=model,
                    linewidth=(
                        2.4
                        if model == "B10"
                        else 1.4
                    ),
                    markersize=5
                )

            ax.set_title(
                f"{month.capitalize()} | "
                f"Noise SD = {noise}"
            )

            ax.set_xticks(counts)

            ax.grid(alpha=0.2)

            if j == 0:

                ax.set_ylabel(
                    f"MAE ({PM})"
                )

            if i == 1:

                ax.set_xlabel(
                    "Available monitoring stations"
                )

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        frameon=False
    )

    fig.subplots_adjust(
        bottom=0.14,
        wspace=0.20,
        hspace=0.30
    )

    save(
        fig,
        "figure_02_noise_robustness"
    )


# ===============================================
# FIGURE 3: PAIRED BOOTSTRAP COMPARISONS
# ===============================================

def figure3():

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4.0),
        gridspec_kw={
            "width_ratios": [2, 1]
        },
        layout="constrained"
    )

    month_colors = {
        "february": "#0072B2",
        "july": "#D55E00"
    }

    comparator_groups = [
        ["B2", "B7", "B8"],
        ["B5"]
    ]

    for ax, comparators in zip(
        axes,
        comparator_groups
    ):

        for j, month in enumerate(TEST):

            for i, model in enumerate(
                comparators
            ):

                row = primary[
                    (primary.period == month)
                    & (
                        primary.metric
                        == f"MAE_B10_minus_{model}"
                    )
                ].iloc[0]

                y = i + (
                    -0.11
                    if j == 0
                    else 0.11
                )

                ax.plot(
                    [row.CI_low, row.CI_high],
                    [y, y],
                    color=month_colors[month],
                    lw=2
                )

                ax.scatter(
                    row.estimate,
                    y,
                    color=month_colors[month],
                    marker=(
                        "o"
                        if j == 0
                        else "s"
                    ),
                    s=45,
                    zorder=3,
                    label=(
                        month.capitalize()
                        if i == 0
                        else None
                    )
                )

        ax.axvline(
            0,
            color="#555555",
            linestyle="--",
            linewidth=1
        )

        ax.set_yticks(
            range(len(comparators)),
            [
                f"B10 − {m}"
                for m in comparators
            ]
        )

        ax.set_ylim(
            len(comparators) - 0.5,
            -0.5
        )

        ax.set_xlabel(
            f"Paired MAE difference ({PM})"
        )

        ax.grid(
            axis="x",
            alpha=0.2
        )

    axes[0].set_title(
        "Conventional comparison models"
    )

    axes[1].set_title(
        "Known-noise reference"
    )

    axes[0].legend(
        loc="best",
        frameon=False
    )

    fig.suptitle(
        "Paired estimates and 95% bootstrap "
        "intervals (7-day blocks)"
    )

    save(
        fig,
        "figure_03_paired_comparisons"
    )


# ===============================================
# FIGURE 4: UNCERTAINTY CALIBRATION
# ===============================================

def figure4():

    models = [
        "B5",
        "B8",
        "B10"
    ]

    metrics = [
        (
            "Coverage_95",
            "Coverage (%)",
            100
        ),
        (
            "Interval_Width",
            f"Mean interval width ({PM})",
            1
        ),
        (
            "Interval_Score",
            f"Mean interval score ({PM})",
            1
        ),
    ]

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(9, 8),
        sharey="row"
    )

    x = np.arange(len(models))

    for i, (
        metric,
        label,
        scale
    ) in enumerate(metrics):

        for j, month in enumerate(TEST):

            ax = axes[i, j]

            g = intervals[
                intervals.month == month
            ]

            versions = [
                ("nominal", "#A6B3C1"),
                ("calibrated", "#009E73")
            ]

            for k, (
                version,
                color
            ) in enumerate(versions):

                y = (
                    g[g.version == version]
                    .set_index("model")
                    .reindex(models)[metric]
                    * scale
                )

                assert np.isfinite(y).all()

                ax.bar(
                    x + (k - 0.5) * 0.35,
                    y,
                    width=0.35,
                    color=color,
                    label=version.capitalize()
                )

            if i == 0:

                ax.axhline(
                    95,
                    color="#D55E00",
                    linestyle="--",
                    label="95% target"
                )

                ax.set_ylim(0, 105)

                ax.set_title(
                    month.capitalize()
                )

            ax.set_xticks(
                x,
                models
            )

            ax.grid(
                axis="y",
                alpha=0.2
            )

            ax.set_axisbelow(True)

            if j == 0:

                ax.set_ylabel(label)

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False
    )

    fig.subplots_adjust(
        bottom=0.10,
        hspace=0.35,
        wspace=0.15
    )

    save(
        fig,
        "figure_04_calibration_tradeoffs"
    )


# ===============================================
# FIGURE 5: STATISTICAL SENSITIVITY
# ===============================================

def figure5():

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 6.2),
        sharex="row",
        layout="constrained"
    )

    for i, model in enumerate(
        ["B5", "B8"]
    ):

        metric = (
            f"MAE_B10_minus_{model}"
        )

        ax = axes[i, 0]

        g = boot[
            (
                boot.period
                == "validation_average"
            )
            & (
                boot.stations.astype(str)
                == "all"
            )
            & (
                boot.noise.astype(str)
                == "all"
            )
            & (boot.metric == metric)
        ].sort_values("block_days")

        assert list(
            g.block_days
        ) == [3, 7, 14]

        y = np.arange(len(g))

        for yi, row in zip(
            y,
            g.itertuples()
        ):

            ax.plot(
                [row.CI_low, row.CI_high],
                [yi, yi],
                color=COLORS["B10"],
                lw=2
            )

            ax.scatter(
                row.estimate,
                yi,
                color=COLORS["B10"],
                s=40
            )

        ax.set_yticks(
            y,
            [
                f"{d} days"
                for d in g.block_days
            ]
        )

        ax.invert_yaxis()

        ax.set_ylabel(
            f"B10 − {model}"
        )

        ax.set_title(
            "Block-length sensitivity"
        )

        ax = axes[i, 1]

        month_colors = [
            "#0072B2",
            "#D55E00"
        ]

        for j, (
            month,
            color
        ) in enumerate(
            zip(TEST, month_colors)
        ):

            g = folds[
                (folds.month == month)
                & (folds.metric == metric)
            ].sort_values("excluded_fold")

            assert list(
                g.excluded_fold
            ) == [1, 2, 3, 4]

            ax.scatter(
                g.estimate,
                g.excluded_fold
                + (j - 0.5) * 0.18,
                color=color,
                marker=["o", "s"][j],
                label=month.capitalize(),
                s=40
            )

        ax.set_yticks(
            range(1, 5),
            [
                f"Fold {i}"
                for i in range(1, 5)
            ]
        )

        ax.set_ylim(
            4.5,
            0.5
        )

        ax.set_title(
            "Excluded evaluation fold"
        )

        if i == 0:

            ax.legend(
                frameon=False,
                loc="best"
            )

        for a in axes[i]:

            a.axvline(
                0,
                color="#555555",
                linestyle="--",
                linewidth=1
            )

            a.grid(
                axis="x",
                alpha=0.2
            )

            a.set_xlabel(
                f"Paired MAE difference ({PM})"
            )

    save(
        fig,
        "figure_05_sensitivity"
    )


# ===============================================
# MAIN
# ===============================================

if __name__ == "__main__":

    figure1()
    figure2()
    figure3()
    figure4()
    figure5()

    print(
        "\nPublication figures completed."
    )

    print(
        "Output:",
        OUTPUT
    )