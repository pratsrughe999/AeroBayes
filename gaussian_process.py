from pathlib import Path

import numpy as np
import pandas as pd

from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist


# Convert coordinates to approximate kilometres
def coordinates(data):

    x = (
        (data["longitude"].to_numpy() - 7.5)
        * 111.32
        * np.cos(np.deg2rad(51.5))
    )

    y = (
        (data["latitude"].to_numpy() - 51.5)
        * 110.57
    )

    return np.column_stack([x, y])


# Matern 3/2 covariance kernel
def matern_kernel(x1, x2, length_scale, variance):

    distance = cdist(x1, x2)

    z = np.sqrt(3) * distance / length_scale

    return variance * (1 + z) * np.exp(-z)


# Gaussian process prediction
def spatial_gp(x_train, y_train, x_test):

    length_scale = 40.0

    mean = np.mean(y_train)
    variance = max(np.var(y_train), 1.0)

    noise_variance = 0.1 * variance

    K = matern_kernel(
        x_train, x_train,
        length_scale, variance
    )

    K += (
        noise_variance + 1e-8
    ) * np.eye(len(x_train))

    K_cross = matern_kernel(
        x_train, x_test,
        length_scale, variance
    )

    # Stable numerical solution
    factor = cho_factor(K)

    alpha = cho_solve(
        factor, y_train - mean
    )

    prediction = mean + K_cross.T @ alpha

    v = cho_solve(factor, K_cross)

    prediction_variance = (
        variance
        + noise_variance
        - np.sum(K_cross * v, axis=0)
    )

    std = np.sqrt(
        np.maximum(prediction_variance, 1e-10)
    )

    return prediction, std


def main():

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

    # Use the same four geographical folds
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

            y_train = daily_train[
                "uba_pm25_ug_m3"
            ].to_numpy()

            mean, std = spatial_gp(
                x_train, y_train, x_test
            )

            out = daily_test.copy()

            out["B3"] = mean
            out["std"] = std
            out["lower_95"] = mean - 1.96 * std
            out["upper_95"] = mean + 1.96 * std

            results.append(out)

    results = pd.concat(
        results, ignore_index=True
    )

    assert len(results) == len(df)

    actual = results["uba_pm25_ug_m3"]
    error = results["B3"] - actual

    coverage = (
        (actual >= results["lower_95"])
        & (actual <= results["upper_95"])
    ).mean()

    metrics = {
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Bias": np.mean(error),
        "Coverage_95": coverage,
        "Mean_Interval_Width": np.mean(
            results["upper_95"]
            - results["lower_95"]
        )
    }

    print("\n===== GP BASELINE RESULTS =====")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    output = Path("results/gp_baseline")
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "predictions.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        output / "metrics.csv",
        index=False
    )


if __name__ == "__main__":
    main()