from pathlib import Path

import numpy as np
import pandas as pd

from gaussian_process import coordinates, spatial_gp


# 1. Load the integrated dataset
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

results = []

# 2. Use the same spatial validation folds
for fold in range(1, 5):

    print(f"Processing fold {fold}")

    train = df[df["fold"] != fold]
    test = df[df["fold"] == fold]

    # Reconstruct each day separately
    for date, daily_test in test.groupby("date_utc"):

        daily_train = train[
            train["date_utc"] == date
        ]

        x_train = coordinates(daily_train)
        x_test = coordinates(daily_test)

        # 3. Calculate CAMS errors at known stations
        residuals = (
            daily_train["uba_pm25_ug_m3"]
            - daily_train["cams_pm25_ug_m3"]
        ).to_numpy()

        # 4. Learn spatial forecast corrections
        correction, std = spatial_gp(
            x_train,
            residuals,
            x_test
        )

        # 5. Correct CAMS at hidden stations
        prediction = (
            daily_test["cams_pm25_ug_m3"].to_numpy()
            + correction
        )

        out = daily_test.copy()

        out["gp_correction"] = correction
        out["B4"] = prediction
        out["std"] = std
        out["lower_95"] = prediction - 1.96 * std
        out["upper_95"] = prediction + 1.96 * std

        results.append(out)


# 6. Combine held-out predictions
results = pd.concat(
    results, ignore_index=True
)

assert len(results) == len(df)

assert not results.duplicated(
    ["station_code", "date_utc"]
).any()

actual = results["uba_pm25_ug_m3"]
error = results["B4"] - actual

coverage = (
    (actual >= results["lower_95"])
    & (actual <= results["upper_95"])
).mean()


# 7. Evaluate AeroBayes
metrics = {
    "MAE": np.mean(np.abs(error)),
    "RMSE": np.sqrt(np.mean(error ** 2)),
    "Bias": np.mean(error),
    "Coverage_95": coverage,
    "Mean_Interval_Width": np.mean(
        results["upper_95"]
        - results["lower_95"]
    ),
    "Negative_Predictions": (
        results["B4"] < 0
    ).sum()
}

print("\n===== AEROBAYES / B4 RESULTS =====")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")


# 8. Save experimental results
output = Path("results/multifidelity_gp")
output.mkdir(parents=True, exist_ok=True)

results.to_csv(
    output / "predictions.csv",
    index=False
)

pd.DataFrame([metrics]).to_csv(
    output / "metrics.csv",
    index=False
)

print("\nMulti-fidelity experiment completed!")