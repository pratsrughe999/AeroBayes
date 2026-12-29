from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ==========================================
# VALIDATION DIRECTORIES
# ==========================================

ROOT = Path(__file__).resolve().parent

FEB = ROOT / "validation" / "february_2025"

FROZEN = FEB / "frozen_january"

OUTPUT = FEB / "results"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# IMPORT FROZEN JANUARY MODELS
# ==========================================

sys.path.insert(
    0, str(FROZEN)
)

from gaussian_process import coordinates, spatial_gp
from mean_uncertainty_gp import mean_uncertainty_gp


# ==========================================
# EXPERIMENTAL SETTINGS
# ==========================================

STATION_COUNTS = [5, 10, 15, 21]
NOISE_LEVELS = [0.0, 2.0, 5.0]
REPETITIONS = 10

MODELS = [
    "B0", "B1", "B2", "B3",
    "B4", "B5", "B6"
]


# ==========================================
# LOAD FEBRUARY DATA
# ==========================================

df = pd.read_csv(
    FEB / "data/processed/aerobayes_dataset.csv"
)

folds = pd.read_csv(
    FROZEN / "station_folds.csv"
)

calibration = pd.read_csv(
    FROZEN / "calibration_factors.csv"
)

df = df.merge(

    folds[
        ["station_code", "fold"]
    ],

    on="station_code",

    validate="many_to_one"
)

assert len(df) == 781

assert df["station_code"].nunique() == 28

assert df["date_utc"].str.startswith(
    "2025-02"
).all()

calibration_lookup = {

    (int(row.stations), float(row.noise)):
        row.calibration_quantile

    for row in calibration.itertuples()
}

assert len(calibration_lookup) == 12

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

        # Reproduce January station selections
        station_rng = np.random.default_rng(

            np.random.SeedSequence(
                [2025, fold, repetition]
            )
        )

        station_order = station_rng.permutation(
            station_codes
        )

        # Independent February corruption draws
        noise_rng = np.random.default_rng(

            np.random.SeedSequence(
                [2025, 2, fold, repetition]
            )
        )

        train["random_noise"] = (
            noise_rng.standard_normal(
                len(train)
            )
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

                q = calibration_lookup[
                    (count, noise)
                ]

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
                    # B1: Station mean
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

                    correction_b4, b4_std = spatial_gp(

                        x_train,

                        residual,

                        x_test
                    )

                    b4 = cams_test + correction_b4


                    # ======================
                    # B5: Noise-aware AeroBayes
                    # ======================

                    correction_b5, b5_std, adjusted_std = (

                        mean_uncertainty_gp(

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

                    b6, b6_std, _ = mean_uncertainty_gp(

                        x_train,

                        y_train,

                        x_test,

                        noise_sigma=noise
                    )


                    # ======================
                    # MATHEMATICAL CHECK
                    # ======================

                    if noise == 0:

                        assert np.allclose(b5, b4)

                        assert np.allclose(b6, b3)


                    # ======================
                    # SAVE PREDICTIONS
                    # ======================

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

                    out["adjusted_std"] = adjusted_std

                    # Fixed January calibration factor
                    out["calibration_quantile"] = q

                    out["calibrated_lower"] = (

                        b5 - q * adjusted_std
                    )

                    out["calibrated_upper"] = (

                        b5 + q * adjusted_std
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
# POINT PREDICTION EVALUATION
# ==========================================

point_metrics = []

interval_metrics = []

for (count, noise, rep), group in results.groupby(

    ["stations", "noise", "repetition"]

):

    actual = group[
        "uba_pm25_ug_m3"
    ].to_numpy()

    for model in MODELS:

        predicted = group[model].to_numpy()

        error = predicted - actual

        point_metrics.append({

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

            "Negative_Predictions": np.sum(
                predicted < 0
            )
        })


    # ======================================
    # UNCERTAINTY EVALUATION
    # ======================================

    b5 = group["B5"].to_numpy()

    original_std = group[
        "B5_std"
    ].to_numpy()

    adjusted_std = group[
        "adjusted_std"
    ].to_numpy()

    uncertainty_versions = {

        "original": (
            b5 - 1.96 * original_std,
            b5 + 1.96 * original_std
        ),

        "adjusted": (
            b5 - 1.96 * adjusted_std,
            b5 + 1.96 * adjusted_std
        ),

        "calibrated": (
            group["calibrated_lower"].to_numpy(),
            group["calibrated_upper"].to_numpy()
        )
    }

    for version, (lower, upper) in (
        uncertainty_versions.items()
    ):

        coverage = np.mean(

            (actual >= lower)

            & (actual <= upper)
        )

        width = upper - lower

        score = (

            width

            + 40 * np.maximum(
                lower - actual, 0
            )

            + 40 * np.maximum(
                actual - upper, 0
            )
        )

        interval_metrics.append({

            "stations": count,

            "noise": noise,

            "repetition": rep,

            "version": version,

            "Coverage_95": coverage,

            "Interval_Width": np.mean(width),

            "Interval_Score": np.mean(score)
        })


# ==========================================
# AGGREGATE RESULTS
# ==========================================

point_metrics = pd.DataFrame(
    point_metrics
)

interval_metrics = pd.DataFrame(
    interval_metrics
)

point_summary = point_metrics.groupby(

    ["stations", "noise", "model"],

    as_index=False

).agg(

    MAE=("MAE", "mean"),

    MAE_SD=("MAE", "std"),

    RMSE=("RMSE", "mean"),

    Bias=("Bias", "mean"),

    Negative_Predictions=(
        "Negative_Predictions", "mean"
    )
)

interval_summary = interval_metrics.groupby(

    ["stations", "noise", "version"],

    as_index=False

).agg(

    Coverage_95=("Coverage_95", "mean"),

    Coverage_SD=("Coverage_95", "std"),

    Interval_Width=("Interval_Width", "mean"),

    Interval_Score=("Interval_Score", "mean")
)


# ==========================================
# SAVE INDEPENDENT VALIDATION RESULTS
# ==========================================

results.to_csv(

    OUTPUT / "predictions.csv",

    index=False
)

point_metrics.to_csv(

    OUTPUT / "repetition_metrics.csv",

    index=False
)

point_summary.to_csv(

    OUTPUT / "point_summary.csv",

    index=False
)

interval_metrics.to_csv(

    OUTPUT / "interval_metrics.csv",

    index=False
)

interval_summary.to_csv(

    OUTPUT / "interval_summary.csv",

    index=False
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n===== FEBRUARY VALIDATION: MAE =====")

print(

    point_summary.pivot(

        index=["stations", "noise"],

        columns="model",

        values="MAE"

    ).round(4)
)

print("\n===== FEBRUARY VALIDATION: RMSE =====")

print(

    point_summary.pivot(

        index=["stations", "noise"],

        columns="model",

        values="RMSE"

    ).round(4)
)

print("\n===== FEBRUARY INTERVAL COVERAGE =====")

print(

    interval_summary.pivot(

        index=["stations", "noise"],

        columns="version",

        values="Coverage_95"

    ).round(4)
)

print("\n===== FEBRUARY INTERVAL SCORE =====")

print(

    interval_summary.pivot(

        index=["stations", "noise"],

        columns="version",

        values="Interval_Score"

    ).round(4)
)

print("\nIndependent February validation completed!")

print(f"Results saved in: {OUTPUT}")