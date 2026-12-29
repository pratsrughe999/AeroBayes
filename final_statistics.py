from pathlib import Path
import argparse
import itertools

import numpy as np
import pandas as pd


MODELS = [f"B{i}" for i in range(11)]
INTERVAL_MODELS = ["B5", "B8", "B10"]

COUNTS = [5, 10, 15, 21]
NOISES = [0.0, 2.0, 5.0]

MONTHS = ["january", "february", "july"]
TEST_MONTHS = ["february", "july"]

SIZES = {
    "january": 864,
    "february": 781,
    "july": 857
}

MONTH_NUMBER = {
    "january": 1,
    "february": 2,
    "july": 7
}

KEYS = [
    "station_code",
    "date_utc",
    "fold",
    "repetition",
    "stations",
    "noise"
]

BLOCKS = [3, 7, 14]

N_BOOT = 4000
SEED = 20251223


def load_data(root, month):

    if month == "july":
        path = (
            root
            / "validation/july_2025/results/predictions.csv"
        )
    else:
        path = (
            root
            / "results/unknown_noise"
            / month
            / "predictions.csv"
        )

    df = pd.read_csv(path)

    assert len(df) == SIZES[month] * 120

    assert not df.duplicated(KEYS).any()

    assert df.station_code.nunique() == 28

    assert (
        df.groupby(["station_code", "date_utc"])
        .size()
        .eq(120)
        .all()
    )

    assert (
        df.groupby(
            ["stations", "noise", "repetition"]
        )
        .size()
        .eq(SIZES[month])
        .all()
    )

    assert set(df.stations) == set(COUNTS)
    assert set(df.noise) == set(NOISES)
    assert set(df.repetition) == set(range(10))
    assert set(df.fold) == {1, 2, 3, 4}

    assert df.date_utc.str.startswith(
        f"2025-{MONTH_NUMBER[month]:02d}"
    ).all()

    assert np.isfinite(
        df[MODELS + ["uba_pm25_ug_m3"]]
    ).all().all()

    return df


def measurement_table(df, factors):

    result = df[KEYS].copy()

    y = df.uba_pm25_ug_m3.to_numpy()

    for model in MODELS:

        result[f"AE_{model}"] = np.abs(
            df[model].to_numpy() - y
        )

    for model in INTERVAL_MODELS:

        q = df.stations.map(
            factors[
                factors.model == model
            ].set_index("stations")["quantile"]
        ).to_numpy()

        std = df[f"{model}_std"].to_numpy()

        assert np.isfinite(q).all()

        assert (
            np.isfinite(std).all()
            and (std > 0).all()
        )

        ae = result[f"AE_{model}"].to_numpy()

        versions = [
            ("nominal", 1.96 * std),
            ("calibrated", q * std)
        ]

        for version, half in versions:

            name = f"{model}_{version}"

            result[f"coverage_{name}"] = (
                ae <= half
            ).astype(float)

            result[f"width_{name}"] = 2 * half

            result[f"score_{name}"] = (
                2 * half
                + 40 * np.maximum(ae - half, 0)
            )

    return result


def contrast_table(measures):

    result = measures[KEYS].copy()

    # Negative differences indicate lower error for B10.

    for model in MODELS:

        if model != "B10":

            result[f"MAE_B10_minus_{model}"] = (
                measures.AE_B10
                - measures[f"AE_{model}"]
            )

    for model in ["B5", "B8"]:

        result[f"IS_B10_minus_{model}"] = (
            measures.score_B10_calibrated
            - measures[f"score_{model}_calibrated"]
        )

    result["IS_B10_calibrated_minus_nominal"] = (
        measures.score_B10_calibrated
        - measures.score_B10_nominal
    )

    result["B10_calibrated_coverage"] = (
        measures.coverage_B10_calibrated
    )

    return result


def daily_arrays(g):

    cols = [
        c for c in g.columns
        if c not in KEYS
    ]

    grouped = g.groupby("date_utc", sort=True)

    dates = grouped.size().index

    assert len(dates) in [28, 31]

    assert (
        pd.to_datetime(dates)
        .to_series()
        .diff()
        .dropna()
        .eq(pd.Timedelta(days=1))
        .all()
    )

    sums = grouped[cols].sum().to_numpy()

    counts = grouped.size().to_numpy()

    return cols, sums, counts


def bootstrap_weights(n_days, block_days, seed):

    rng = np.random.default_rng(seed)

    n_blocks = (
        n_days + block_days - 1
    ) // block_days

    starts = rng.integers(
        0,
        n_days,
        size=(N_BOOT, n_blocks)
    )

    sampled = (
        starts[:, :, None]
        + np.arange(block_days)[None, None, :]
    ) % n_days

    sampled = sampled.reshape(
        N_BOOT, -1
    )[:, :n_days]

    weights = np.zeros(
        (N_BOOT, n_days),
        dtype=np.int32
    )

    np.add.at(
        weights,
        (
            np.arange(N_BOOT)[:, None],
            sampled
        ),
        1
    )

    assert (
        weights.sum(axis=1) == n_days
    ).all()

    return weights


def bootstrap_summary(tables):

    rows = []

    scopes = [
        ("all", "all")
    ] + list(
        itertools.product(COUNTS, NOISES)
    )

    for count, noise in scopes:

        month_data = {}

        for month in TEST_MONTHS:

            g = tables[month]

            if count != "all":

                g = g[
                    (g.stations == count)
                    & (g.noise == noise)
                ]

            month_data[month] = daily_arrays(g)

        for block in BLOCKS:

            draws = {}
            point = {}

            for month in TEST_MONTHS:

                cols, sums, counts = month_data[month]

                w = bootstrap_weights(
                    len(counts),
                    block,
                    SEED
                    + MONTH_NUMBER[month] * 100
                    + block
                )

                draws[month] = (
                    (w @ sums)
                    / (w @ counts)[:, None]
                )

                point[month] = (
                    sums.sum(axis=0)
                    / counts.sum()
                )

            # Equal monthly weighting.
            # Conditional on the two observed months.

            draws["validation_average"] = (
                draws["february"]
                + draws["july"]
            ) / 2

            point["validation_average"] = (
                point["february"]
                + point["july"]
            ) / 2

            periods = (
                TEST_MONTHS
                + ["validation_average"]
            )

            for period in periods:

                lo, hi = np.quantile(
                    draws[period],
                    [0.025, 0.975],
                    axis=0
                )

                for metric, estimate, lower, upper in zip(
                    cols,
                    point[period],
                    lo,
                    hi
                ):

                    rows.append(
                        (
                            period,
                            count,
                            noise,
                            block,
                            metric,
                            estimate,
                            lower,
                            upper
                        )
                    )

    return pd.DataFrame(
        rows,
        columns=[
            "period",
            "stations",
            "noise",
            "block_days",
            "metric",
            "estimate",
            "CI_low",
            "CI_high"
        ]
    )


def descriptive_summary(measures):

    rows = []

    for month, df in measures.items():

        for (count, noise), g in df.groupby(
            ["stations", "noise"]
        ):

            for model in MODELS:

                rows.append(
                    (
                        month,
                        count,
                        noise,
                        model,
                        g[f"AE_{model}"].mean()
                    )
                )

    detail = pd.DataFrame(
        rows,
        columns=[
            "month",
            "stations",
            "noise",
            "model",
            "MAE"
        ]
    )

    aggregate = detail.groupby(
        ["month", "model"],
        as_index=False
    ).MAE.mean()

    intervals = []

    for month, df in measures.items():

        for model in INTERVAL_MODELS:

            for version in [
                "nominal",
                "calibrated"
            ]:

                name = f"{model}_{version}"

                intervals.append(
                    (
                        month,
                        model,
                        version,
                        df[f"coverage_{name}"].mean(),
                        df[f"width_{name}"].mean(),
                        df[f"score_{name}"].mean()
                    )
                )

    intervals = pd.DataFrame(
        intervals,
        columns=[
            "month",
            "model",
            "version",
            "Coverage_95",
            "Interval_Width",
            "Interval_Score"
        ]
    )

    return detail, aggregate, intervals


def fold_sensitivity(tables):

    rows = []

    for month in TEST_MONTHS:

        df = tables[month]

        cols = [
            c for c in df.columns
            if c not in KEYS
        ]

        for fold in range(1, 5):

            values = df.loc[
                df.fold != fold,
                cols
            ].mean()

            rows.extend(
                (
                    month,
                    fold,
                    metric,
                    value
                )
                for metric, value in values.items()
            )

    return pd.DataFrame(
        rows,
        columns=[
            "month",
            "excluded_fold",
            "metric",
            "estimate"
        ]
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent
    )

    root = parser.parse_args().project_root.resolve()

    output = root / "results/final_statistics"

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    factors = pd.read_csv(
        root
        / "validation/july_2025/frozen_january"
        / "results/b10_calibration"
        / "frozen_january_factors.csv"
    )

    assert len(factors) == 12

    assert not factors.duplicated(
        ["model", "stations"]
    ).any()

    assert set(
        zip(factors.model, factors.stations)
    ) == {
        (m, c)
        for m in INTERVAL_MODELS
        for c in COUNTS
    }

    assert (
        np.isfinite(factors["quantile"]).all()
        and (factors["quantile"] > 0).all()
    )

    measures = {}

    for month in MONTHS:

        measures[month] = measurement_table(
            load_data(root, month),
            factors
        )

        print(
            f"{month.capitalize()}: "
            f"{len(measures[month]):,} rows verified.",
            flush=True
        )

    tables = {
        m: contrast_table(measures[m])
        for m in TEST_MONTHS
    }

    detail, aggregate, intervals = (
        descriptive_summary(measures)
    )

    print("\n===== THREE-MONTH MAE =====")

    print(
        aggregate.pivot(
            index="model",
            columns="month",
            values="MAE"
        )
        .reindex(MODELS)[MONTHS]
        .round(4)
        .to_string()
    )

    print("\n===== CALIBRATED INTERVALS =====")

    print(
        intervals[
            intervals.version == "calibrated"
        ]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nRunning paired day-block bootstrap...",
        flush=True
    )

    boot = bootstrap_summary(tables)

    sensitivity = fold_sensitivity(tables)

    detail.to_csv(
        output / "scenario_MAE.csv",
        index=False
    )

    aggregate.to_csv(
        output / "three_month_MAE.csv",
        index=False
    )

    intervals.to_csv(
        output / "interval_summary.csv",
        index=False
    )

    boot.to_csv(
        output / "block_bootstrap.csv",
        index=False
    )

    sensitivity.to_csv(
        output / "fold_sensitivity.csv",
        index=False
    )

    primary = boot[
        (boot.stations == "all")
        & (boot.noise == "all")
        & (boot.block_days == 7)
    ].copy()

    primary.to_csv(
        output / "primary_7day_comparisons.csv",
        index=False
    )

    print(
        "\n===== VALIDATION AVERAGE: "
        "7-DAY BLOCKS ====="
    )

    print(
        primary[
            primary.period == "validation_average"
        ][
            [
                "metric",
                "estimate",
                "CI_low",
                "CI_high"
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\n===== B10 VS B2, B5, B7, B8 "
        "BY MONTH ====="
    )

    print(
        primary[
            primary.period.isin(TEST_MONTHS)
            & primary.metric.isin(
                [
                    "MAE_B10_minus_B2",
                    "MAE_B10_minus_B5",
                    "MAE_B10_minus_B7",
                    "MAE_B10_minus_B8"
                ]
            )
        ][
            [
                "period",
                "metric",
                "estimate",
                "CI_low",
                "CI_high"
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\n===== BLOCK-LENGTH SENSITIVITY ====="
    )

    print(
        boot[
            (boot.stations == "all")
            & (boot.noise == "all")
            & (boot.period == "validation_average")
            & boot.metric.isin(
                [
                    "MAE_B10_minus_B5",
                    "MAE_B10_minus_B8"
                ]
            )
        ][
            [
                "block_days",
                "metric",
                "estimate",
                "CI_low",
                "CI_high"
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\n===== FOLD SENSITIVITY ====="
    )

    print(
        sensitivity[
            sensitivity.metric.isin(
                [
                    "MAE_B10_minus_B5",
                    "MAE_B10_minus_B8"
                ]
            )
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nFinal statistical analysis completed.")

    print(
        "Exploratory intervals, not "
        "independent-repetition significance tests."
    )

    print("Results:", output)


if __name__ == "__main__":
    main()