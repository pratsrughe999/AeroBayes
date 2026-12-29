from pathlib import Path

import numpy as np
import pandas as pd

df = pd.read_csv(
    "data/processed/aerobayes_dataset.csv"
)

output = Path("results/spatial_baselines")
output.mkdir(parents=True, exist_ok=True)

# 1. Create fixed geographical folds
stations = (
    df[["station_code", "latitude", "longitude"]]
    .drop_duplicates()
    .sort_values(
        ["longitude", "latitude", "station_code"]
    )
    .reset_index(drop=True)
)

assert len(stations) == 28
assert stations["station_code"].is_unique

stations["fold"] = np.repeat(
    [1, 2, 3, 4], 7
)

stations.to_csv(
    "data/processed/station_folds.csv",
    index=False
)

df = df.merge(
    stations[["station_code", "fold"]],
    on="station_code",
    validate="many_to_one"
)

predictions = []

# 2. Hide one geographical group at a time
for fold in range(1, 5):

    train = df[df["fold"] != fold].copy()
    test = df[df["fold"] == fold].copy()

    # Calculate corrections using training stations only
    train["residual"] = (
        train["uba_pm25_ug_m3"]
        - train["cams_pm25_ug_m3"]
    )

    daily_stats = train.groupby("date_utc").agg(
        station_mean=("uba_pm25_ug_m3", "mean"),
        bias_correction=("residual", "mean")
    )

    test = test.merge(
        daily_stats,
        on="date_utc",
        how="left",
        validate="many_to_one"
    )

    assert test["station_mean"].notna().all()

    # B0: Raw CAMS
    test["B0"] = test["cams_pm25_ug_m3"]

    # B1: Ground station mean
    test["B1"] = test["station_mean"]

    # B2: Bias-corrected CAMS
    test["B2"] = (
        test["cams_pm25_ug_m3"]
        + test["bias_correction"]
    ).clip(lower=0)

    predictions.append(test)

    print(f"\nFold {fold}")
    print("Training stations:", train.station_code.nunique())
    print("Testing stations:", test.station_code.nunique())

# 3. Combine held-out predictions
results = pd.concat(
    predictions, ignore_index=True
)

assert len(results) == len(df)
assert not results.duplicated(
    ["station_code", "date_utc"]
).any()

# 4. Evaluate each baseline
metrics = []

for model in ["B0", "B1", "B2"]:

    error = (
        results[model]
        - results["uba_pm25_ug_m3"]
    )

    metrics.append({
        "Model": model,
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Bias": np.mean(error)
    })

summary = pd.DataFrame(metrics)

print("\n===== SPATIAL BASELINE RESULTS =====")
print(summary.to_string(index=False))

summary.to_csv(
    output / "metrics.csv",
    index=False
)

results.to_csv(
    output / "predictions.csv",
    index=False
)

print("\nExperiment completed successfully!")