
from pathlib import Path
import argparse

import numpy as np
import pandas as pd


ALPHA = 0.05

MODELS = ["B5", "B8", "B10"]

KEYS = [
    "station_code",
    "date_utc",
    "fold",
    "repetition",
    "stations",
    "noise"
]

SCENARIO = [
    "fold",
    "repetition",
    "stations",
    "noise"
]


def load_predictions(root, month):

    df = pd.read_csv(
        root
        / "results/unknown_noise"
        / month
        / "predictions.csv"
    )

    expected_month = (
        "2025-01"
        if month == "january"
        else "2025-02"
    )

    expected_rows = (
        103680
        if month == "january"
        else 93720
    )

    assert len(df) == expected_rows

    assert not df.duplicated(KEYS).any()

    assert df.date_utc.str.startswith(
        expected_month
    ).all()

    assert set(df.stations) == {5, 10, 15, 21}

    assert set(df.noise) == {0.0, 2.0, 5.0}

    assert set(df.repetition) == set(range(10))

    assert set(df.fold) == {1, 2, 3, 4}

    cols = [
        "uba_pm25_ug_m3",
        "B10_estimated_noise"
    ]

    for model in MODELS:

        cols.extend([
            model,
            f"{model}_std"
        ])

        assert (df[f"{model}_std"] > 0).all()

    assert np.isfinite(df[cols]).all().all()

    return df


def fit_calibration(january):

    # True measurement noise is deliberately
    # excluded from calibration inputs.

    rows = []

    for model in MODELS:

        for stations, g in january.groupby(
            "stations"
        ):

            abs_error = np.abs(
                g[model] - g.uba_pm25_ug_m3
            )

            standardized_error = (
                abs_error / g[f"{model}_std"]
            )

            q = float(

                np.quantile(

                    standardized_error,

                    1 - ALPHA,

                    method="higher"

                )

            )

            rows.append((

                model,

                stations,

                q,

                q / 1.96,

                len(g)

            ))

    factors = pd.DataFrame(

        rows,

        columns=[

            "model",

            "stations",

            "quantile",

            "scale_factor",

            "development_rows"

        ]

    )

    assert len(factors) == len(MODELS) * 4

    assert (factors["quantile"] > 0).all()

    return factors


def evaluate(
    df,
    factors,
    month,
    output
):

    result = df[KEYS + [

        "uba_pm25_ug_m3",

        "B10_estimated_noise"

    ]].copy()

    actual = df.uba_pm25_ug_m3.to_numpy()

    metrics = []

    for model in MODELS:

        lookup = factors[
            factors.model == model
        ].set_index("stations")["quantile"]

        q = df.stations.map(lookup).to_numpy()

        assert np.isfinite(q).all()

        prediction = df[model].to_numpy()

        std = df[f"{model}_std"].to_numpy()

        abs_error = np.abs(
            prediction - actual
        )

        result[model] = prediction

        for version, half in [

            ("nominal", 1.96 * std),

            ("calibrated", q * std)

        ]:

            lower = prediction - half

            upper = prediction + half

            prefix = f"{model}_{version}"

            result[
                f"{prefix}_lower"
            ] = lower

            result[
                f"{prefix}_upper"
            ] = upper

            # Evaluation metrics

            tmp = df[[

                "stations",

                "noise",

                "repetition"

            ]].copy()

            tmp["MAE"] = abs_error

            tmp["Coverage_95"] = (

                (actual >= lower)

                & (actual <= upper)

            ).astype(float)

            tmp["Interval_Width"] = (

                upper - lower

            )

            tmp["Interval_Score"] = (

                upper - lower

                + (2 / ALPHA)

                * np.maximum(
                    lower - actual,
                    0
                )

                + (2 / ALPHA)

                * np.maximum(
                    actual - upper,
                    0
                )

            )

            # True noise is used only to
            # report performance by scenario.

            rep = tmp.groupby(

                [
                    "stations",
                    "noise",
                    "repetition"
                ],

                as_index=False

            ).mean(numeric_only=True)

            rep["model"] = model

            rep["version"] = version

            metrics.append(rep)

    metrics = pd.concat(

        metrics,

        ignore_index=True

    )

    summary = metrics.groupby(

        [
            "model",
            "version",
            "stations",
            "noise"
        ],

        as_index=False

    )[[

        "MAE",

        "Coverage_95",

        "Interval_Width",

        "Interval_Score"

    ]].mean()

    paired = summary.pivot(

        index=[
            "model",
            "stations",
            "noise"
        ],

        columns="version",

        values=[

            "Coverage_95",

            "Interval_Width",

            "Interval_Score"

        ]

    )

    paired.columns = [

        f"{m}_{v}"

        for m, v in paired.columns

    ]

    paired = paired.reset_index()

    paired["score_change"] = (

        paired["Interval_Score_calibrated"]

        - paired["Interval_Score_nominal"]

    )

    # Save results

    dest = output / month

    dest.mkdir(exist_ok=True)

    result.to_csv(

        dest / "interval_predictions.csv",

        index=False

    )

    metrics.to_csv(

        dest / "repetition_metrics.csv",

        index=False

    )

    summary.to_csv(

        dest / "summary.csv",

        index=False

    )

    paired.to_csv(

        dest / "calibration_comparison.csv",

        index=False

    )

    print(

        f"\n===== {month.upper()} "

        "B10 CALIBRATION ====="

    )

    print(

        paired[
            paired.model == "B10"
        ].round(4).to_string(index=False)

    )

    print(

        f"\n===== {month.upper()} "

        "CALIBRATED MODEL COMPARISON ====="

    )

    print(

        summary[

            summary.version == "calibrated"

        ].groupby("model")[[

            "MAE",

            "Coverage_95",

            "Interval_Width",

            "Interval_Score"

        ]].mean().round(4).to_string()

    )

    print(f"\nSaved results to {dest}")

    return summary.assign(month=month)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--project-root",

        type=Path,

        default=Path(__file__).resolve().parent

    )

    root = (
        parser.parse_args()
        .project_root
        .resolve()
    )

    output = root / "results/b10_calibration"

    output.mkdir(

        parents=True,

        exist_ok=True

    )

    # =====================================
    # JANUARY DEVELOPMENT
    # =====================================

    jan = load_predictions(
        root,
        "january"
    )

    factors = fit_calibration(jan)

    factors.to_csv(

        output / "frozen_january_factors.csv",

        index=False

    )

    print(

        "\n===== FROZEN JANUARY "

        "CALIBRATION FACTORS ====="

    )

    print(
        factors.round(4).to_string(index=False)
    )

    a = evaluate(

        jan,

        factors,

        "january",

        output

    )

    # =====================================
    # FEBRUARY VALIDATION
    # =====================================

    factors = pd.read_csv(

        output / "frozen_january_factors.csv"

    )

    feb = load_predictions(
        root,
        "february"
    )

    # Verify the effective noise estimates
    # were frozen and not changed in February.

    a_noise = jan[

        SCENARIO + ["B10_estimated_noise"]

    ].drop_duplicates()

    b_noise = feb[

        SCENARIO + ["B10_estimated_noise"]

    ].drop_duplicates()

    verify = a_noise.merge(

        b_noise,

        on=SCENARIO,

        how="outer",

        validate="one_to_one",

        indicator=True

    )

    assert len(verify) == 480

    assert (
        verify["_merge"] == "both"
    ).all()

    np.testing.assert_allclose(

        verify.B10_estimated_noise_x,

        verify.B10_estimated_noise_y

    )

    b = evaluate(

        feb,

        factors,

        "february",

        output

    )

    pd.concat(

        [a, b],

        ignore_index=True

    ).to_csv(

        output / "two_month_summary.csv",

        index=False

    )

    print(

        "\nB10 calibration completed. "

        "B0-B10 point predictions unchanged."

    )


if __name__ == "__main__":

    main()
