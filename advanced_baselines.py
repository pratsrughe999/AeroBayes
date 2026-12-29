
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve


# ==========================================
# EXPERIMENTAL PARAMETERS
# ==========================================

COUNTS = [5, 10, 15, 21]
NOISES = [0.0, 2.0, 5.0]
REPETITIONS = 10

POWER = 2.0
LENGTH_KM = 40.0
NUGGET_RATIO = 0.1

MODELS = [f"B{i}" for i in range(9)]

KEYS = [
    "station_code",
    "date_utc",
    "fold",
    "repetition",
    "stations",
    "noise"
]

Z95 = 1.96


# ==========================================
# COORDINATE CONVERSION
# ==========================================

def coordinates(frame):

    x = (
        (frame["longitude"].to_numpy() - 7.5)
        * 111.32
        * np.cos(np.deg2rad(51.5))
    )

    y = (
        (frame["latitude"].to_numpy() - 51.5)
        * 110.57
    )

    return np.column_stack((x, y))


# ==========================================
# B7: INVERSE DISTANCE WEIGHTING
# ==========================================

def idw(x_train, residual, x_test):

    d = cdist(x_train, x_test)

    exact = d <= 1e-10

    weights = (
        1.0 / np.maximum(d, 1e-10) ** POWER
    )

    # Handle coincident locations
    coincident = exact.any(axis=0)

    weights[:, coincident] = (
        exact[:, coincident]
    )

    weights /= weights.sum(axis=0)

    return residual @ weights


# ==========================================
# MATERN 3/2 COVARIANCE
# ==========================================

def matern32(x1, x2, variance):

    distance = cdist(x1, x2)

    z = (
        np.sqrt(3.0)
        * distance
        / LENGTH_KM
    )

    return variance * (1.0 + z) * np.exp(-z)


# ==========================================
# B8: ORDINARY KRIGING
# ==========================================

def ordinary_kriging(
    x_train,
    residual,
    x_test
):

    n = len(residual)

    variance = max(
        float(np.var(residual)),
        1.0
    )

    nugget = NUGGET_RATIO * variance

    # Training covariance matrix
    K = matern32(
        x_train,
        x_train,
        variance
    )

    K += (
        nugget + 1e-8
    ) * np.eye(n)

    # Cross-covariance
    k = matern32(
        x_train,
        x_test,
        variance
    )

    # Cholesky decomposition
    cf = cho_factor(K)

    one = np.ones(n)

    Kinv_one = cho_solve(cf, one)
    Kinv_k = cho_solve(cf, k)

    denom = float(one @ Kinv_one)

    # Ordinary kriging weights
    correction_factor = (
        1.0 - one @ Kinv_k
    ) / denom

    weights = (
        Kinv_k
        + Kinv_one[:, None]
        * correction_factor[None, :]
    )

    # Mathematical verification
    np.testing.assert_allclose(
        weights.sum(axis=0),
        1.0,
        rtol=0,
        atol=1e-9
    )

    prediction = residual @ weights

    # Prediction variance including
    # uncertainty in the unknown mean
    pred_var = (
        variance
        + nugget
        - np.sum(k * Kinv_k, axis=0)
        + (1.0 - one @ Kinv_k) ** 2 / denom
    )

    std = np.sqrt(
        np.maximum(pred_var, 1e-10)
    )

    # Reproduce original B4 prediction
    # to verify experimental consistency
    mean = residual.mean()

    b4 = (
        mean
        + k.T @ cho_solve(
            cf,
            residual - mean
        )
    )

    # Generalized least-squares mean
    mu_gls = float(
        Kinv_one @ residual / denom
    )

    return prediction, std, b4, mu_gls


# ==========================================
# FUNCTION SANITY CHECKS
# ==========================================

def check_functions():

    x = np.array([
        [0., 0.],
        [10., 0.],
        [20., 0.]
    ])

    z = np.array([1., 2., 3.])

    np.testing.assert_allclose(
        idw(x, z, x),
        z
    )

    pred, sd, _, _ = ordinary_kriging(
        x,
        np.full(3, 2.),
        np.array([[15., 2.]])
    )

    np.testing.assert_allclose(
        pred,
        2.
    )

    assert np.all(np.isfinite(sd))
    assert np.all(sd > 0)


# ==========================================
# DATASET PATHS
# ==========================================

def paths(root, month):

    if month == "january":

        return (
            root / "data/processed/aerobayes_dataset.csv",
            root / "data/processed/station_folds.csv",
            root / "results/noise_aware/predictions.csv"
        )

    feb = root / "validation/february_2025"

    return (
        feb / "data/processed/aerobayes_dataset.csv",
        feb / "frozen_january/station_folds.csv",
        feb / "results/predictions.csv"
    )


# ==========================================
# RUN MONTHLY EXPERIMENT
# ==========================================

def run_month(root, month):

    data_file, fold_file, archived_file = (
        paths(root, month)
    )

    df = pd.read_csv(data_file)

    folds = pd.read_csv(fold_file)

    df = df.merge(
        folds[["station_code", "fold"]],
        on="station_code",
        validate="many_to_one"
    )

    assert not df.duplicated([
        "station_code",
        "date_utc"
    ]).any()

    assert df.station_code.nunique() == 28

    assert set(df.fold) == {1, 2, 3, 4}

    expected_month = (
        {"2025-01"}
        if month == "january"
        else {"2025-02"}
    )

    assert set(
        df.date_utc.str[:7]
    ) == expected_month

    old = pd.read_csv(archived_file)

    assert not old.duplicated(KEYS).any()

    all_rows = []

    # ======================================
    # SPATIAL CROSS-VALIDATION
    # ======================================

    for fold in range(1, 5):

        train = df[df.fold != fold].copy()

        test = df[df.fold == fold].copy()

        station_codes = sorted(
            train.station_code.unique()
        )

        assert len(station_codes) == 21

        test_by_date = list(
            test.groupby("date_utc")
        )

        for rep in range(REPETITIONS):

            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [2025, fold, rep]
                )
            )

            station_order = rng.permutation(
                station_codes
            )

            # independent February noise
            if month == "february":

                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [2025, 2, fold, rep]
                    )
                )

            train["random_noise"] = (
                rng.standard_normal(len(train))
            )

            for count in COUNTS:

                selected = train[
                    train.station_code.isin(
                        station_order[:count]
                    )
                ]

                train_by_date = dict(
                    tuple(
                        selected.groupby("date_utc")
                    )
                )

                for noise in NOISES:

                    for date, daily_test in test_by_date:

                        daily_train = train_by_date[date]

                        x_train = coordinates(daily_train)

                        x_test = coordinates(daily_test)

                        observed = daily_train[
                            "uba_pm25_ug_m3"
                        ].to_numpy()

                        y_train = (
                            observed
                            + noise
                            * daily_train.random_noise.to_numpy()
                        )

                        cams_train = daily_train[
                            "cams_pm25_ug_m3"
                        ].to_numpy()

                        cams_test = daily_test[
                            "cams_pm25_ug_m3"
                        ].to_numpy()

                        residual = (
                            y_train - cams_train
                        )

                        # ==================
                        # B7: CAMS + IDW
                        # ==================

                        b7 = (
                            cams_test
                            + idw(
                                x_train,
                                residual,
                                x_test
                            )
                        )

                        # ==================
                        # B8: CAMS + KRIGING
                        # ==================

                        (
                            kriged,
                            b8_std,
                            b4_replay,
                            mean_gls
                        ) = ordinary_kriging(
                            x_train,
                            residual,
                            x_test
                        )

                        b8 = cams_test + kriged

                        # ==================
                        # STORE PREDICTIONS
                        # ==================

                        out = daily_test[[
                            "station_code",
                            "date_utc",
                            "fold",
                            "uba_pm25_ug_m3"
                        ]].copy()

                        out["repetition"] = rep
                        out["stations"] = count
                        out["noise"] = noise

                        out["available_today"] = len(
                            daily_train
                        )

                        # Original model replay checks
                        out["replayed_B0"] = cams_test

                        out["replayed_B1"] = (
                            y_train.mean()
                        )

                        out["replayed_B2"] = np.maximum(
                            cams_test + residual.mean(),
                            0.0
                        )

                        out["replayed_B4"] = (
                            cams_test + b4_replay
                        )

                        out["B7"] = b7
                        out["B8"] = b8
                        out["B8_std"] = b8_std

                        out["B8_gls_mean_residual"] = (
                            mean_gls
                        )

                        all_rows.append(out)

            print(
                f"{month.capitalize()} | "
                f"Fold {fold}/4 | "
                f"Repetition {rep + 1}/{REPETITIONS}",
                flush=True
            )

    # ======================================
    # COMBINE PREDICTIONS
    # ======================================

    new = pd.concat(
        all_rows,
        ignore_index=True
    )

    expected_rows = (
        len(df)
        * len(COUNTS)
        * len(NOISES)
        * REPETITIONS
    )

    assert len(new) == len(old) == expected_rows

    assert not new.duplicated(KEYS).any()

    combined = old.merge(
        new,
        on=KEYS,
        how="outer",
        validate="one_to_one",
        suffixes=("", "_replay"),
        indicator=True
    )

    assert (
        combined["_merge"] == "both"
    ).all()

    combined = combined.drop(
        columns="_merge"
    )

    # ======================================
    # VERIFY ORIGINAL EXPERIMENT
    # ======================================

    for col in [
        "available_today",
        "uba_pm25_ug_m3"
    ]:

        np.testing.assert_allclose(
            combined[col],
            combined[f"{col}_replay"],
            rtol=1e-9,
            atol=1e-8
        )

        combined = combined.drop(
            columns=f"{col}_replay"
        )

    for col in [
        "B0",
        "B1",
        "B2",
        "B4"
    ]:

        np.testing.assert_allclose(
            combined[col],
            combined[f"replayed_{col}"],
            rtol=1e-9,
            atol=1e-8
        )

        combined = combined.drop(
            columns=f"replayed_{col}"
        )

    assert np.isfinite(
        combined[MODELS + ["B8_std"]]
    ).all().all()

    print(
        f"\nVerified {len(combined):,} prediction rows."
    )

    print(
        "Original model replay checks passed."
    )

    # ======================================
    # EVALUATION METRICS
    # ======================================

    rows = []

    for (count, noise, rep), g in combined.groupby(
        ["stations", "noise", "repetition"]
    ):

        for model in MODELS:

            err = (
                g[model]
                - g.uba_pm25_ug_m3
            )

            ae = err.abs()

            sd_col = f"{model}_std"

            coverage = np.nan
            width = np.nan
            score = np.nan

            if sd_col in g:

                half = Z95 * g[sd_col]

                coverage = (
                    ae <= half
                ).mean()

                width = (
                    2 * half
                ).mean()

                score = (
                    2 * half
                    + 40 * np.maximum(
                        ae - half,
                        0
                    )
                ).mean()

            rows.append({

                "stations": count,
                "noise": noise,
                "repetition": rep,
                "model": model,

                "MAE": ae.mean(),

                "RMSE": np.sqrt(
                    (err ** 2).mean()
                ),

                "Bias": err.mean(),

                "Negative_Predictions": (
                    g[model] < 0
                ).sum(),

                "Coverage_95": coverage,

                "Interval_Width": width,

                "Interval_Score": score

            })

    metrics = pd.DataFrame(rows)

    # ======================================
    # AGGREGATE ACROSS REPETITIONS
    # ======================================

    summary = metrics.groupby(
        ["stations", "noise", "model"],
        as_index=False
    ).agg(

        MAE=("MAE", "mean"),

        MAE_SD=("MAE", "std"),

        RMSE=("RMSE", "mean"),

        Bias=("Bias", "mean"),

        Negative_Predictions=(
            "Negative_Predictions",
            "mean"
        ),

        Coverage_95=(
            "Coverage_95",
            "mean"
        ),

        Interval_Width=(
            "Interval_Width",
            "mean"
        ),

        Interval_Score=(
            "Interval_Score",
            "mean"
        )
    )

    # ======================================
    # PAIRED MODEL COMPARISONS
    # ======================================

    wide = metrics.pivot(

        index=[
            "stations",
            "noise",
            "repetition"
        ],

        columns="model",

        values="MAE"
    )

    comparisons = []

    for comparator in [
        "B2",
        "B4",
        "B7",
        "B8"
    ]:

        differences = (
            wide["B5"]
            - wide[comparator]
        ).rename(
            "B5_minus_baseline_MAE"
        ).reset_index()

        for (count, noise), g in differences.groupby(
            ["stations", "noise"]
        ):

            d = g.B5_minus_baseline_MAE

            comparisons.append({

                "stations": count,

                "noise": noise,

                "comparator": comparator,

                "B5_minus_baseline_MAE": d.mean(),

                "repetition_SD": d.std(),

                "B5_win_fraction": (
                    d < -1e-10
                ).mean(),

                "tie_fraction": (
                    d.abs() <= 1e-10
                ).mean()

            })

    comparison = pd.DataFrame(comparisons)

    # ======================================
    # SAVE RESULTS
    # ======================================

    out_dir = (
        root
        / "results"
        / "advanced_baselines"
        / month
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    combined.to_csv(
        out_dir / "predictions.csv",
        index=False
    )

    metrics.to_csv(
        out_dir / "repetition_metrics.csv",
        index=False
    )

    summary.to_csv(
        out_dir / "summary.csv",
        index=False
    )

    comparison.to_csv(
        out_dir / "paired_comparisons.csv",
        index=False
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print(
        f"\n===== {month.upper()} — MAE ====="
    )

    print(
        summary.pivot(
            index=["stations", "noise"],
            columns="model",
            values="MAE"
        ).round(4).to_string()
    )

    print(
        f"\n===== {month.upper()} — "
        "B8 NOMINAL INTERVAL METRICS ====="
    )

    print(
        summary[
            summary.model == "B8"
        ][[
            "stations",
            "noise",
            "Coverage_95",
            "Interval_Width",
            "Interval_Score"
        ]].round(4).to_string(index=False)
    )

    print(
        f"\n===== {month.upper()} — "
        "B5 VS NEW BASELINES ====="
    )

    print(
        comparison[
            comparison.comparator.isin([
                "B7", "B8"
            ])
        ].round(4).to_string(index=False)
    )

    print(
        f"\nResults saved in: {out_dir}\n",
        flush=True
    )

    return summary.assign(
        month=month
    )


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="AeroBayes advanced baselines"
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent
    )

    parser.add_argument(
        "--month",
        choices=[
            "january",
            "february",
            "both"
        ],
        default="both"
    )

    args = parser.parse_args()

    root = args.project_root.resolve()

    check_functions()

    months = (
        ["january", "february"]
        if args.month == "both"
        else [args.month]
    )

    tables = [
        run_month(root, month)
        for month in months
    ]

    if len(tables) == 2:

        pd.concat(
            tables,
            ignore_index=True
        ).to_csv(
            root
            / "results/advanced_baselines/two_month_summary.csv",
            index=False
        )

    print(
        "\nAdvanced baselines completed successfully."
    )

    print(
        "Archived B0-B6 results were not modified."
    )


if __name__ == "__main__":
    main()
