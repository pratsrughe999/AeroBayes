from pathlib import Path

import numpy as np
import pandas as pd

from gaussian_process import coordinates, spatial_gp

# Experimental parameters
STATION_COUNTS = [5, 10, 15, 21]
NOISE_LEVELS = [0.0, 2.0, 5.0]
REPETITIONS = 10

# Load data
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

for fold in range(1, 5):

    train = df[df["fold"] != fold].copy()
    test = df[df["fold"] == fold].copy()

    station_codes = sorted(
        train["station_code"].unique()
    )

    for repetition in range(REPETITIONS):

        # Reproducible random generator
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [2025, fold, repetition]
            )
        )

        # Nested subsets of monitoring stations
        station_order = rng.permutation(station_codes)

        # Common noise draws for fair comparisons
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

                    y_train = daily_train[
                        "noisy_uba"
                    ].to_numpy()

                    cams_train = daily_train[
                        "cams_pm25_ug_m3"
                    ].to_numpy()

                    cams_test = daily_test[
                        "cams_pm25_ug_m3"
                    ].to_numpy()

                    residual = y_train - cams_train

                    # B0: Raw CAMS
                    b0 = cams_test

                    # B1: Ground station mean
                    b1 = np.full(
                        len(daily_test),
                        np.mean(y_train)
                    )

                    # B2: Simple bias correction
                    b2 = np.maximum(
                        cams_test + np.mean(residual),
                        0
                    )

                    # B3: Single-fidelity GP
                    b3, b3_std = spatial_gp(
                        x_train, y_train, x_test
                    )

                    # B4: AeroBayes
                    correction, b4_std = spatial_gp(
                        x_train, residual, x_test
                    )

                    b4 = cams_test + correction

                    out = daily_test[
                        [
                            "station_code",
                            "date_utc",
                            "uba_pm25_ug_m3",
                            "fold"
                        ]
                    ].copy()

                    out["repetition"] = repetition
                    out["stations"] = count
                    out["noise"] = noise
                    out["available_today"] = len(
                        daily_train
                    )

                    out["B0"] = b0
                    out["B1"] = b1
                    out["B2"] = b2
                    out["B3"] = b3
                    out["B4"] = b4

                    out["B3_std"] = b3_std
                    out["B4_std"] = b4_std

                    all_results.append(out)

        print(
            f"Fold {fold}/4 | "
            f"Repetition {repetition + 1}/"
            f"{REPETITIONS} completed"
        )

# Combine predictions
results = pd.concat(
    all_results, ignore_index=True
)

expected = (
    len(df)
    * len(STATION_COUNTS)
    * len(NOISE_LEVELS)
    * REPETITIONS
)

assert len(results) == expected

# Evaluate individual repetitions
metrics = []

for (count, noise, rep), group in results.groupby(
    ["stations", "noise", "repetition"]
):

    actual = group["uba_pm25_ug_m3"].to_numpy()

    for model in ["B0", "B1", "B2", "B3", "B4"]:

        pred = group[model].to_numpy()
        error = pred - actual

        coverage = np.nan
        width = np.nan

        if model in ["B3", "B4"]:

            std = group[f"{model}_std"].to_numpy()

            coverage = np.mean(
                np.abs(error) <= 1.96 * std
            )

            width = np.mean(3.92 * std)

        metrics.append({
            "stations": count,
            "noise": noise,
            "repetition": rep,
            "model": model,
            "MAE": np.mean(np.abs(error)),
            "RMSE": np.sqrt(np.mean(error ** 2)),
            "Bias": np.mean(error),
            "Coverage_95": coverage,
            "Interval_Width": width
        })

metrics = pd.DataFrame(metrics)

summary = metrics.groupby(
    ["stations", "noise", "model"],
    as_index=False
).agg(
    MAE=("MAE", "mean"),
    MAE_SD=("MAE", "std"),
    RMSE=("RMSE", "mean"),
    Bias=("Bias", "mean"),
    Coverage_95=("Coverage_95", "mean"),
    Interval_Width=("Interval_Width", "mean")
)

# Save experiments
output = Path("results/robustness")
output.mkdir(parents=True, exist_ok=True)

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

print("\n===== ROBUSTNESS RESULTS: MAE =====")

print(
    summary.pivot(
        index=["stations", "noise"],
        columns="model",
        values="MAE"
    ).round(4)
)

print("\nRobustness experiment completed!")