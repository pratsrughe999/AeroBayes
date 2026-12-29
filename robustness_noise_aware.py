from pathlib import Path

import numpy as np
import pandas as pd

from scipy.linalg import cho_factor, cho_solve

from gaussian_process import (
    coordinates,
    spatial_gp,
    matern_kernel
)


# ==========================================
# EXPERIMENTAL PARAMETERS
# ==========================================

STATION_COUNTS = [5, 10, 15, 21]
NOISE_LEVELS = [0.0, 2.0, 5.0]
REPETITIONS = 10


# ==========================================
# NOISE-AWARE GAUSSIAN PROCESS
# ==========================================

def noise_aware_gp(
    x_train,
    y_train,
    x_test,
    noise_sigma=0.0
):

    length_scale = 40.0

    mean = np.mean(y_train)
    n = len(y_train)

    measurement_variance = noise_sigma ** 2

    # Separate signal variance from injected noise
    signal_variance = max(
        np.var(y_train)
        - (1 - 1 / n) * measurement_variance,
        1.0
    )

    base_noise = 0.1 * signal_variance

    total_noise = (
        base_noise + measurement_variance
    )

    # Training covariance matrix
    K = matern_kernel(
        x_train,
        x_train,
        length_scale,
        signal_variance
    )

    K += (
        total_noise + 1e-8
    ) * np.eye(n)

    # Cross-covariance matrix
    K_cross = matern_kernel(
        x_train,
        x_test,
        length_scale,
        signal_variance
    )

    # Cholesky decomposition
    factor = cho_factor(K)

    alpha = cho_solve(
        factor,
        y_train - mean
    )

    prediction = mean + K_cross.T @ alpha

    v = cho_solve(factor, K_cross)

    # Predictive uncertainty for clean test targets
    prediction_variance = (
        signal_variance
        + base_noise
        - np.sum(K_cross * v, axis=0)
    )

    std = np.sqrt(
        np.maximum(prediction_variance, 1e-10)
    )

    return prediction, std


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
# SPATIAL CROSS-VALIDATION
# ==========================================

for fold in range(1, 5):

    train = df[df["fold"] != fold].copy()
    test = df[df["fold"] == fold].copy()

    station_codes = sorted(
        train["station_code"].unique()
    )

    assert len(station_codes) == 21

    for repetition in range(REPETITIONS):

        # Reproduce the original experiment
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

        # ----------------------------------
        # Station availability experiment
        # ----------------------------------

        for count in STATION_COUNTS:

            selected = train[
                train["station_code"].isin(
                    station_order[:count]
                )
            ].copy()

            # ------------------------------
            # Measurement noise experiment
            # ------------------------------

            for noise in NOISE_LEVELS:

                selected["noisy_uba"] = (
                    selected["uba_pm25_ug_m3"]
                    + noise * selected["random_noise"]
                )

                # Daily spatial reconstruction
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

                    # ======================
                    # B0: Raw CAMS
                    # ======================

                    b0 = cams_test

                    # ======================
                    # B1: Ground station mean
                    # ======================

                    b1 = np.full(
                        len(daily_test),
                        np.mean(y_train)
                    )

                    # ======================
                    # B2: Bias correction
                    # ======================

                    b2 = np.maximum(
                        cams_test + np.mean(residual),
                        0
                    )

                    # ======================
                    # B3: Single-fidelity GP
                    # ======================

                    b3, b3_std = spatial_gp(
                        x_train,
                        y_train,
                        x_test
                    )

                    # ======================
                    # B4: Original AeroBayes
                    # ======================

                    correction, b4_std = spatial_gp(
                        x_train,
                        residual,
                        x_test
                    )

                    b4 = cams_test + correction

                    # ======================
                    # B5: Noise-aware AeroBayes
                    # ======================

                    correction_b5, b5_std = (
                        noise_aware_gp(
                            x_train,
                            residual,
                            x_test,
                            noise_sigma=noise
                        )
                    )

                    b5 = cams_test + correction_b5

                    # ======================
                    # B6: Noise-aware
                    # single-fidelity GP
                    # ======================

                    b6, b6_std = noise_aware_gp(
                        x_train,
                        y_train,
                        x_test,
                        noise_sigma=noise
                    )

                    # ======================
                    # Mathematical sanity check
                    # ======================

                    if noise == 0:

                        assert np.allclose(b4, b5)
                        assert np.allclose(b3, b6)

                        assert np.allclose(
                            b4_std, b5_std
                        )

                        assert np.allclose(
                            b3_std, b6_std
                        )

                    # ======================
                    # Store predictions
                    # ======================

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
                    out["B5"] = b5
                    out["B6"] = b6

                    out["B3_std"] = b3_std
                    out["B4_std"] = b4_std
                    out["B5_std"] = b5_std
                    out["B6_std"] = b6_std

                    all_results.append(out)

        print(
            f"Fold {fold}/4 | "
            f"Repetition {repetition + 1}/"
            f"{REPETITIONS} completed"
        )


# ==========================================
# COMBINE EXPERIMENTAL RESULTS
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

assert not results.duplicated(
    [
        "station_code",
        "date_utc",
        "stations",
        "noise",
        "repetition"
    ]
).any()

print("\nTotal prediction rows:", len(results))


# ==========================================
# EVALUATION METRICS
# ==========================================

metrics = []

MODELS = [
    "B0",
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6"
]

GP_MODELS = [
    "B3",
    "B4",
    "B5",
    "B6"
]

for (count, noise, rep), group in results.groupby(
    ["stations", "noise", "repetition"]
):

    actual = group[
        "uba_pm25_ug_m3"
    ].to_numpy()

    for model in MODELS:

        pred = group[model].to_numpy()

        error = pred - actual

        coverage = np.nan
        width = np.nan

        # Predictive uncertainty evaluation
        if model in GP_MODELS:

            std = group[
                f"{model}_std"
            ].to_numpy()

            coverage = np.mean(
                np.abs(error) <= 1.96 * std
            )

            width = np.mean(
                3.92 * std
            )

        metrics.append({

            "stations": count,
            "noise": noise,
            "repetition": rep,
            "model": model,

            "MAE": np.mean(
                np.abs(error)
            ),

            "RMSE": np.sqrt(
                np.mean(error ** 2)
            ),

            "Bias": np.mean(error),

            "Coverage_95": coverage,

            "Interval_Width": width,

            "Negative_Predictions": np.sum(
                pred < 0
            )
        })

metrics = pd.DataFrame(metrics)


# ==========================================
# AGGREGATE ACROSS REPETITIONS
# ==========================================

summary = metrics.groupby(
    ["stations", "noise", "model"],
    as_index=False
).agg(

    MAE=("MAE", "mean"),

    MAE_SD=("MAE", "std"),

    RMSE=("RMSE", "mean"),

    Bias=("Bias", "mean"),

    Coverage_95=("Coverage_95", "mean"),

    Interval_Width=("Interval_Width", "mean"),

    Negative_Predictions=(
        "Negative_Predictions",
        "mean"
    )
)


# ==========================================
# PAIRED MODEL COMPARISONS
# ==========================================

paired = metrics.pivot(
    index=[
        "stations",
        "noise",
        "repetition"
    ],
    columns="model",
    values="MAE"
).reset_index()

paired["B5_minus_B4"] = (
    paired["B5"] - paired["B4"]
)

paired["B5_minus_B2"] = (
    paired["B5"] - paired["B2"]
)

paired["B5_minus_B6"] = (
    paired["B5"] - paired["B6"]
)

comparison = paired.groupby(
    ["stations", "noise"],
    as_index=False
).agg(

    B5_vs_B4_mean=(
        "B5_minus_B4", "mean"
    ),

    B5_vs_B4_win_rate=(
        "B5_minus_B4",
        lambda x: (x < 0).mean()
    ),

    B5_vs_B2_mean=(
        "B5_minus_B2", "mean"
    ),

    B5_vs_B2_win_rate=(
        "B5_minus_B2",
        lambda x: (x < 0).mean()
    ),

    B5_vs_B6_mean=(
        "B5_minus_B6", "mean"
    ),

    B5_vs_B6_win_rate=(
        "B5_minus_B6",
        lambda x: (x < 0).mean()
    )
)


# ==========================================
# SAVE RESULTS
# ==========================================

output = Path("results/noise_aware")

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

comparison.to_csv(
    output / "paired_comparisons.csv",
    index=False
)


# ==========================================
# DISPLAY EXPERIMENTAL RESULTS
# ==========================================

print("\n===== NOISE-AWARE EXPERIMENT: MAE =====")

print(
    summary.pivot(
        index=["stations", "noise"],
        columns="model",
        values="MAE"
    ).round(4)
)

print("\n===== RMSE COMPARISON =====")

print(
    summary.pivot(
        index=["stations", "noise"],
        columns="model",
        values="RMSE"
    ).round(4)
)

print("\n===== PREDICTION INTERVAL COVERAGE =====")

print(
    summary[
        summary["model"].isin(GP_MODELS)
    ].pivot(
        index=["stations", "noise"],
        columns="model",
        values="Coverage_95"
    ).round(4)
)

print("\n===== PAIRED MODEL COMPARISONS =====")

print(
    comparison.round(4).to_string(index=False)
)

print("\nNoise-aware experiment completed!")
print(f"Results saved in: {output}")