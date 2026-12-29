from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

output = Path("results/robustness")

summary = pd.read_csv(
    output / "summary.csv"
)

repetitions = pd.read_csv(
    output / "repetition_metrics.csv"
)

# 1. Visualise robustness
fig, axes = plt.subplots(
    1, 3, figsize=(15, 5),
    sharey=True
)

colors = {
    "B0": "#999999",
    "B1": "#D97706",
    "B2": "#64748B",
    "B3": "#2563EB",
    "B4": "#16A34A"
}

for ax, noise in zip(axes, [0, 2, 5]):

    subset = summary[summary["noise"] == noise]

    for model in colors:

        data = subset[
            subset["model"] == model
        ].sort_values("stations")

        ax.errorbar(
            data["stations"],
            data["MAE"],
            yerr=data["MAE_SD"],
            marker="o",
            capsize=3,
            label=model,
            color=colors[model],
            linewidth=2
        )

    ax.set_title(f"Noise σ = {noise}")
    ax.set_xlabel("Available monitoring stations")
    ax.set_xticks([5, 10, 15, 21])
    ax.grid(alpha=0.2)

axes[0].set_ylabel("MAE (µg/m³)")
axes[-1].legend()

fig.suptitle(
    "AeroBayes: Influence of Station Availability "
    "and Measurement Noise"
)

fig.tight_layout()

fig.savefig(
    output / "robustness_comparison.png",
    dpi=300
)

# 2. Paired comparisons across repetitions
paired = repetitions.pivot(
    index=["stations", "noise", "repetition"],
    columns="model",
    values="MAE"
).reset_index()

paired["B4_minus_B2"] = paired["B4"] - paired["B2"]
paired["B4_minus_B3"] = paired["B4"] - paired["B3"]

comparison = paired.groupby(
    ["stations", "noise"],
    as_index=False
).agg(
    B4_vs_B2_mean=("B4_minus_B2", "mean"),
    B4_vs_B2_sd=("B4_minus_B2", "std"),
    B4_vs_B2_win_rate=(
        "B4_minus_B2",
        lambda x: (x < 0).mean()
    ),
    B4_vs_B3_mean=("B4_minus_B3", "mean"),
    B4_vs_B3_win_rate=(
        "B4_minus_B3",
        lambda x: (x < 0).mean()
    )
)

comparison.to_csv(
    output / "paired_comparisons.csv",
    index=False
)

print("\n===== PAIRED MODEL COMPARISONS =====")
print(comparison.round(4).to_string(index=False))

# 3. Inspect uncertainty calibration
gp = summary[
    summary["model"].isin(["B3", "B4"])
]

print("\n===== PREDICTION INTERVAL COVERAGE =====")

print(
    gp.pivot(
        index=["stations", "noise"],
        columns="model",
        values="Coverage_95"
    ).round(4)
)

print("\nAnalysis completed successfully!")
plt.show()