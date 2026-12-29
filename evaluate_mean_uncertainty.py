from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gaussian_process import coordinates
from mean_uncertainty_gp import mean_uncertainty_gp


# ==========================================
# EXPERIMENTAL PARAMETERS
# ==========================================

STATION_COUNTS = [5, 10, 15, 21]
NOISE_LEVELS = [0.0, 2.0, 5.0]
REPETITIONS = 10
ALPHA = 0.05


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(
    "data/processed/aerobayes_dataset.csv"
)

folds = pd.read_csv(
    "data/processed/station_folds.csv"
)

df = df.merge(
    folds[["station_code", "fold"]],
    on="station_code",
    validate="many_to_one"
)

all_results = []


# ==========================================
# REPRODUCE THE PREVIOUS EXPERIMENT
# ==========================================

for fold in range(1, 5):

    train = df[df["fold"] != fold].copy()
    test = df[df["fold"] == fold].copy()

    station_codes = sorted(
        train["station_code"].unique()
    )

    for repetition in range(REPETITIONS):

        rng = np.random.default_rng(
            np.random.SeedSequence(
                [2025, fold, repetition]
            )
        )

        station_order = rng.permutation(
            station_codes
        )

        train["random_noise"] = rng.standard_normal(
            len(train)
        )

        for count in STATION_COUNTS:

            selected = train[
                train["station_code"].isin(
                    station_order[:count]
                )
            ].copy()

            for noise in NOISE_LEVELS:

                selected["noisy_uba"] = (
                    selected["uba_pm25_ug_m3"]
                    + noise * selected["random_noise"]
                )

                for date, daily_test in test.groupby(
                    "date_utc"
                ):

                    daily_train = selected[
                        selected["date_utc"] == date
                    ]

                    assert len(daily_train) > 0

                    x_train = coordinates(daily_train)
                    x_test = coordinates(daily_test)

                    residual = (
                        daily_train["noisy_uba"]
                        - daily_train["cams_pm25_ug_m3"]
                    ).to_numpy()

                    cams_test = daily_test[
                        "cams_pm25_ug_m3"
                    ].to_numpy()

                    # Original and adjusted uncertainty
                    correction, original_std, adjusted_std = (
                        mean_uncertainty_gp(
                            x_train,
                            residual,
                            x_test,
                            noise_sigma=noise
                        )
                    )

                    prediction = cams_test + correction

                    out = daily_test[
                        [
                            "station_code",
                            "date_utc",
                            "uba_pm25_ug_m3",
                            "fold"
                        ]
                    ].copy()

                    out["stations"] = count
                    out["noise"] = noise
                    out["repetition"] = repetition

                    out["prediction"] = prediction

                    out["original_std"] = original_std
                    out["adjusted_std"] = adjusted_std

                    # Original 95% interval
                    out["original_lower"] = (
                        prediction - 1.96 * original_std
                    )

                    out["original_upper"] = (
                        prediction + 1.96 * original_std
                    )

                    # Adjusted 95% interval
                    out["adjusted_lower"] = (
                        prediction - 1.96 * adjusted_std
                    )

                    out["adjusted_upper"] = (
                        prediction + 1.96 * adjusted_std
                    )

                    all_results.append(out)

        print(
            f"Fold {fold}/4 | "
            f"Repetition {repetition + 1}/"
            f"{REPETITIONS} completed"
        )


# ==========================================
# COMBINE PREDICTIONS
# ==========================================

results = pd.concat(
    all_results,
    ignore_index=True
)

expected = (
    len(df)
    * len(STATION_COUNTS)
    * len(NOISE_LEVELS)
    * REPETITIONS
)

assert len(results) == expected

assert (
    results["adjusted_std"]
    >= results["original_std"] - 1e-10
).all()

print("\nTotal prediction rows:", len(results))


# ==========================================
# VERIFY ORIGINAL B5 PREDICTIONS
# ==========================================

keys = [
    "station_code",
    "date_utc",
    "fold",
    "stations",
    "noise",
    "repetition"
]

previous = pd.read_csv(
    "results/noise_aware/predictions.csv",
    usecols=keys + ["B5", "B5_std"]
)

verification = results.merge(
    previous,
    on=keys,
    validate="one_to_one"
)

assert len(verification) == len(results)

np.testing.assert_allclose(
    verification["prediction"],
    verification["B5"],
    rtol=1e-7,
    atol=1e-8
)

np.testing.assert_allclose(
    verification["original_std"],
    verification["B5_std"],
    rtol=1e-7,
    atol=1e-8
)

print("Original B5 predictions verified successfully.")


# ==========================================
# INTERVAL EVALUATION FUNCTION
# ==========================================

def evaluate_intervals(actual, lower, upper):

    coverage = np.mean(
        (actual >= lower)
        & (actual <= upper)
    )

    width = upper - lower

    # Interval score penalises wide intervals
    # and observations falling outside them
    score = (
        width
        + (2 / ALPHA)
        * np.maximum(lower - actual, 0)
        + (2 / ALPHA)
        * np.maximum(actual - upper, 0)
    )

    return (
        coverage,
        np.mean(width),
        np.mean(score)
    )


# ==========================================
# CALCULATE METRICS
# ==========================================

metrics = []

for (count, noise, rep), group in results.groupby(
    ["stations", "noise", "repetition"]
):

    actual = group[
        "uba_pm25_ug_m3"
    ].to_numpy()

    prediction = group[
        "prediction"
    ].to_numpy()

    error = prediction - actual

    for version in ["original", "adjusted"]:

        lower = group[
            f"{version}_lower"
        ].to_numpy()

        upper = group[
            f"{version}_upper"
        ].to_numpy()

        coverage, width, score = evaluate_intervals(
            actual,
            lower,
            upper
        )

        metrics.append({

            "stations": count,
            "noise": noise,
            "repetition": rep,
            "version": version,

            "MAE": np.mean(
                np.abs(error)
            ),

            "RMSE": np.sqrt(
                np.mean(error ** 2)
            ),

            "Coverage_95": coverage,

            "Interval_Width": width,

            "Interval_Score": score
        })

metrics = pd.DataFrame(metrics)


# ==========================================
# AGGREGATE RESULTS
# ==========================================

summary = metrics.groupby(
    ["stations", "noise", "version"],
    as_index=False
).agg(

    MAE=("MAE", "mean"),

    RMSE=("RMSE", "mean"),

    Coverage_95=("Coverage_95", "mean"),

    Coverage_SD=("Coverage_95", "std"),

    Interval_Width=("Interval_Width", "mean"),

    Interval_Score=("Interval_Score", "mean")
)


# ==========================================
# SAVE EXPERIMENT
# ==========================================

output = Path("results/mean_uncertainty")

output.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(
    output / "predictions.csv",
    index=False
)

metrics.to_csv(
    output / "repetition_metrics.csv",
    index=False
)

summary.to_csv(
    output / "summary.csv",
    index=False
)


# ==========================================
# PRINT COMPARISONS
# ==========================================

print("\n===== 95% INTERVAL COVERAGE =====")

print(
    summary.pivot(
        index=["stations", "noise"],
        columns="version",
        values="Coverage_95"
    ).round(4)
)

print("\n===== MEAN INTERVAL WIDTH =====")

print(
    summary.pivot(
        index=["stations", "noise"],
        columns="version",
        values="Interval_Width"
    ).round(4)
)

print("\n===== INTERVAL SCORE =====")

print(
    summary.pivot(
        index=["stations", "noise"],
        columns="version",
        values="Interval_Score"
    ).round(4)
)


# ==========================================
# VISUALISE UNCERTAINTY COVERAGE
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5),
    sharey=True
)

colors = {
    "original": "#64748B",
    "adjusted": "#16A34A"
}

for ax, noise in zip(
    axes, NOISE_LEVELS
):

    subset = summary[
        summary["noise"] == noise
    ]

    for version in ["original", "adjusted"]:

        values = subset[
            subset["version"] == version
        ].sort_values("stations")

        ax.errorbar(
            values["stations"],
            values["Coverage_95"] * 100,
            yerr=values["Coverage_SD"] * 100,
            marker="o",
            capsize=3,
            linewidth=2,
            color=colors[version],
            label=version.capitalize()
        )

    ax.axhline(
        95,
        linestyle="--",
        color="red",
        label="95% target"
    )

    ax.set_title(f"Noise σ = {noise}")
    ax.set_xlabel("Available stations")
    ax.set_xticks(STATION_COUNTS)
    ax.set_ylim(50, 102)
    ax.grid(alpha=0.2)

axes[0].set_ylabel("Empirical coverage (%)")
axes[-1].legend()

fig.suptitle(
    "AeroBayes — Mean Uncertainty Adjustment"
)

fig.tight_layout()

fig.savefig(
    output / "coverage_comparison.png",
    dpi=300
)

print("\nMean uncertainty experiment completed!")
print(f"Results saved in: {output}")

plt.show()