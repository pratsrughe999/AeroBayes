from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# LOAD JANUARY DEVELOPMENT RESULTS
# ==========================================

df = pd.read_csv(
    "results/mean_uncertainty/predictions.csv"
)

assert (df["adjusted_std"] > 0).all()

ALPHA = 0.05


# ==========================================
# STANDARDISED PREDICTION ERRORS
# ==========================================

df["absolute_error"] = np.abs(
    df["uba_pm25_ug_m3"]
    - df["prediction"]
)

df["standardised_error"] = (
    df["absolute_error"]
    / df["adjusted_std"]
)


# ==========================================
# ESTIMATE CONDITION-SPECIFIC FACTORS
# ==========================================

factors = []

for (stations, noise), group in df.groupby(
    ["stations", "noise"]
):

    quantile = np.quantile(
        group["standardised_error"],
        1 - ALPHA,
        method="higher"
    )

    factors.append({

        "stations": stations,

        "noise": noise,

        "calibration_quantile": quantile,

        "scaling_factor": quantile / 1.96,

        "development_rows": len(group)
    })

factors = pd.DataFrame(factors)


# ==========================================
# APPLY TO JANUARY DEVELOPMENT DATA
# ==========================================

df = df.merge(
    factors[
        [
            "stations",
            "noise",
            "calibration_quantile"
        ]
    ],
    on=["stations", "noise"],
    validate="many_to_one"
)

df["calibrated_lower"] = (
    df["prediction"]
    - df["calibration_quantile"]
    * df["adjusted_std"]
)

df["calibrated_upper"] = (
    df["prediction"]
    + df["calibration_quantile"]
    * df["adjusted_std"]
)


# ==========================================
# DEVELOPMENT DIAGNOSTICS
# ==========================================

actual = df["uba_pm25_ug_m3"]

df["covered"] = (
    (actual >= df["calibrated_lower"])
    & (actual <= df["calibrated_upper"])
)

df["calibrated_width"] = (
    df["calibrated_upper"]
    - df["calibrated_lower"]
)

df["interval_score"] = (
    df["calibrated_width"]
    + (2 / ALPHA) * np.maximum(
        df["calibrated_lower"] - actual,
        0
    )
    + (2 / ALPHA) * np.maximum(
        actual - df["calibrated_upper"],
        0
    )
)

diagnostics = df.groupby(
    ["stations", "noise"],
    as_index=False
).agg(

    Development_Coverage=("covered", "mean"),

    Interval_Width=("calibrated_width", "mean"),

    Interval_Score=("interval_score", "mean")
)


# ==========================================
# SAVE FROZEN CALIBRATION FACTORS
# ==========================================

output = Path("results/calibration")
output.mkdir(parents=True, exist_ok=True)

factors.to_csv(
    output / "calibration_factors.csv",
    index=False
)

diagnostics.to_csv(
    output / "january_diagnostics.csv",
    index=False
)

print("\n===== CALIBRATION FACTORS =====")

print(
    factors.round(4).to_string(index=False)
)

print("\n===== JANUARY DEVELOPMENT DIAGNOSTICS =====")

print(
    diagnostics.round(4).to_string(index=False)
)

print("\nCalibration factors saved successfully.")
print("Independent validation is still required.")