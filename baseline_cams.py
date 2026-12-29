from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load integrated dataset
df = pd.read_csv(
    "data/processed/aerobayes_dataset.csv"
)

# 2. Create results folder
output = Path("results/cams_baseline")
output.mkdir(parents=True, exist_ok=True)

# 3. Define evaluation metrics
def evaluate(data):

    actual = data["uba_pm25_ug_m3"].to_numpy()
    predicted = data["cams_pm25_ug_m3"].to_numpy()

    error = predicted - actual

    return {
        "observations": len(data),
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Bias": np.mean(error),
        "Pearson_r": np.corrcoef(
            actual, predicted
        )[0, 1]
    }

# 4. Evaluate all observations
metrics = evaluate(df)

print("\n===== CAMS BASELINE RESULTS =====")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

# 5. Sensitivity check using complete days
complete = df[df["valid_hours"] == 24]

results = [{"dataset": "all_days", **metrics}]

if len(complete) > 1:
    results.append({
        "dataset": "complete_days",
        **evaluate(complete)
    })

pd.DataFrame(results).to_csv(
    output / "metrics.csv",
    index=False
)

# 6. Create actual vs predicted scatter plot
actual = df["uba_pm25_ug_m3"]
predicted = df["cams_pm25_ug_m3"]

limit = max(actual.max(), predicted.max())

fig, ax = plt.subplots(figsize=(8, 7))

ax.scatter(
    actual,
    predicted,
    alpha=0.45,
    s=18,
    color="#2563EB",
    label="Station-day observations"
)

ax.plot(
    [0, limit],
    [0, limit],
    "--",
    color="red",
    label="Perfect prediction"
)

ax.set_xlabel("UBA observed PM2.5 (µg/m³)")
ax.set_ylabel("CAMS predicted PM2.5 (µg/m³)")
ax.set_title("AeroBayes — CAMS Baseline Evaluation")

ax.set_xlim(0, limit * 1.05)
ax.set_ylim(0, limit * 1.05)
ax.set_aspect("equal")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    output / "actual_vs_predicted.png",
    dpi=300
)

print("\nResults saved successfully!")

plt.show()