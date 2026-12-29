
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from scipy.linalg import helmert
from scipy.spatial.distance import cdist

from hyperparameter_optimisation import (
    COUNTS,
    NOISES,
    REPETITIONS,
    KEYS,
    SCENARIO,
    coordinates,
    matern,
    predict,
    load_month
)


NOISE_GRID = np.arange(0.0, 10.01, 0.5)

LENGTH_KM = 40.0


def estimate_noise(training_days):

    """
    Estimate effective additional noise using
    noisy training residuals only.
    """

    scores = np.zeros(len(NOISE_GRID))

    contrasts = 0

    for distance, residual in training_days:

        n = len(residual)

        if n < 2:
            continue

        # Remove the unknown daily mean
        H = helmert(n, full=False)

        z = H @ residual

        R = matern(
            distance,
            LENGTH_KM,
            1.0
        )

        R_contrast = H @ R @ H.T

        # Daily signal variance for each
        # hypothetical measurement noise level
        variance = np.maximum(
            np.var(residual)
            - (1 - 1 / n) * NOISE_GRID**2,
            1.0
        )

        diagonal = (
            0.1 * variance
            + NOISE_GRID**2
            + 1e-8
        )

        K = (
            variance[:, None, None]
            * R_contrast[None, :, :]
            + diagonal[:, None, None]
            * np.eye(n - 1)[None, :, :]
        )

        L = np.linalg.cholesky(K)

        rhs = np.broadcast_to(
            z[None, :, None],
            (len(NOISE_GRID), n - 1, 1)
        )

        white = np.linalg.solve(
            L,
            rhs
        )[:, :, 0]

        scores += 0.5 * (

            np.sum(
                white**2,
                axis=1
            )

            + 2 * np.log(
                np.diagonal(
                    L,
                    axis1=1,
                    axis2=2
                )
            ).sum(axis=1)

            + (n - 1) * np.log(2 * np.pi)

        )

        contrasts += n - 1

    if contrasts == 0:

        raise ValueError(
            "No usable training contrasts."
        )

    scores /= contrasts

    best = int(np.argmin(scores))

    return float(NOISE_GRID[best]), scores


def run_month(
    root,
    month,
    frozen=None
):

    data, _ = load_month(
        root,
        month
    )

    archive = pd.read_csv(
        root
        / "results/hyperparameter_optimisation"
        / month
        / "predictions.csv"
    )

    january = month == "january"

    out = root / "results/unknown_noise"

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    estimates = []

    candidates = []

    if not january:

        lookup = {

            (
                int(f),
                int(r),
                int(c),
                float(s)
            ): float(t)

            for f, r, c, s, t in frozen[
                SCENARIO + ["estimated_noise"]
            ].itertuples(
                index=False,
                name=None
            )
        }

        assert len(lookup) == 480

    for fold in range(1, 5):

        train = data[
            data.fold != fold
        ].copy()

        test = data[
            data.fold == fold
        ]

        stations = sorted(
            train.station_code.unique()
        )

        assert len(stations) == 21

        tests = {

            date: (
                coordinates(g),
                g.cams_pm25_ug_m3.to_numpy(),
                g.uba_pm25_ug_m3.to_numpy(),
                g.station_code.to_numpy()
            )

            for date, g in test.groupby(
                "date_utc"
            )
        }

        for rep in range(REPETITIONS):

            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [2025, fold, rep]
                )
            )

            order = rng.permutation(stations)

            if not january:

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
                        order[:count]
                    )
                ]

                blocks = []

                for date, g in selected.groupby(
                    "date_utc"
                ):

                    if date not in tests:
                        continue

                    x = coordinates(g)

                    xt, cams, actual, codes = (
                        tests[date]
                    )

                    blocks.append((

                        cdist(x, x),

                        cdist(x, xt),

                        g.uba_pm25_ug_m3.to_numpy()
                        - g.cams_pm25_ug_m3.to_numpy(),

                        g.random_noise.to_numpy(),

                        cams,

                        actual,

                        codes,

                        date

                    ))

                assert len(blocks) == len(tests)

                for noise in NOISES:

                    key = (
                        fold,
                        rep,
                        count,
                        noise
                    )

                    # The true noise is used only
                    # to generate synthetic observations.
                    days = [

                        (
                            d,
                            dc,
                            residual + noise * eps,
                            cams,
                            actual,
                            codes,
                            date
                        )

                        for (
                            d,
                            dc,
                            residual,
                            eps,
                            cams,
                            actual,
                            codes,
                            date
                        ) in blocks
                    ]

                    if january:

                        # Only distances and noisy
                        # training residuals are supplied.
                        training_days = [

                            (day[0], day[2])

                            for day in days
                        ]

                        tau, scores = estimate_noise(
                            training_days
                        )

                        estimates.append(
                            (
                                *key,
                                tau,
                                float(scores.min())
                            )
                        )

                        candidates.extend(

                            (
                                *key,
                                float(t),
                                float(s)
                            )

                            for t, s in zip(
                                NOISE_GRID,
                                scores
                            )
                        )

                    else:

                        # Use frozen January estimates.
                        tau = lookup[key]

                    for (
                        d,
                        dc,
                        residual,
                        cams,
                        actual,
                        codes,
                        date
                    ) in days:

                        # B10:
                        # Estimated additional noise
                        p10, s10 = predict(

                            d,
                            dc,
                            residual,
                            tau,
                            LENGTH_KM

                        )

                        # B5 oracle replay:
                        # Used only to verify alignment.
                        p5, s5 = predict(

                            d,
                            dc,
                            residual,
                            noise,
                            LENGTH_KM

                        )

                        rows.extend(

                            (
                                code,
                                date,
                                fold,
                                rep,
                                count,
                                noise,
                                len(residual),
                                y,
                                tau,
                                c + v,
                                sd,
                                c + v5,
                                sd5
                            )

                            for (
                                code,
                                y,
                                c,
                                v,
                                sd,
                                v5,
                                sd5
                            ) in zip(
                                codes,
                                actual,
                                cams,
                                p10,
                                s10,
                                p5,
                                s5
                            )
                        )

            print(
                f"{month.capitalize()} | "
                f"Fold {fold}/4 | "
                f"Repetition {rep+1}/10",
                flush=True
            )

    new = pd.DataFrame(

        rows,

        columns=KEYS + [

            "available_replay",
            "actual_replay",
            "B10_estimated_noise",
            "B10",
            "B10_std",
            "B5_replay",
            "B5_std_replay"

        ]
    )

    assert (
        len(new)
        == len(archive)
        == len(data) * 120
    )

    assert not new.duplicated(KEYS).any()

    merged = archive.merge(

        new,

        on=KEYS,

        how="outer",

        validate="one_to_one",

        indicator=True

    )

    assert (merged["_merge"] == "both").all()

    checks = {

        "available_replay": "available_today",

        "actual_replay": "uba_pm25_ug_m3",

        "B5_replay": "B5",

        "B5_std_replay": "B5_std"

    }

    for replay, saved in checks.items():

        np.testing.assert_allclose(

            merged[replay],

            merged[saved],

            rtol=1e-8,

            atol=1e-8

        )

    merged = merged.drop(
        columns=[
            "_merge",
            *checks
        ]
    )

    assert np.isfinite(
        merged[["B10", "B10_std"]]
    ).all().all()

    assert (merged.B10_std > 0).all()

    # When the estimated noise equals the
    # injected noise, B10 must reproduce B5.
    same = (
        merged.B10_estimated_noise
        == merged.noise
    )

    for a, b in [

        ("B10", "B5"),

        ("B10_std", "B5_std")

    ]:

        np.testing.assert_allclose(

            merged.loc[same, a],

            merged.loc[same, b],

            rtol=1e-8,

            atol=1e-8

        )

    print(
        f"Verified {len(merged):,} "
        "matched rows and B5 reproduction."
    )

    # Save January noise estimates
    if january:

        params = pd.DataFrame(

            estimates,

            columns=SCENARIO + [

                "estimated_noise",

                "contrast_nll"

            ]
        )

        assert len(params) == 480

        assert not params.duplicated(
            SCENARIO
        ).any()

        params.to_csv(

            out / "frozen_january_noise.csv",

            index=False

        )

        pd.DataFrame(

            candidates,

            columns=SCENARIO + [

                "candidate_noise",

                "contrast_nll"

            ]

        ).to_csv(

            out / "january_candidate_scores.csv",

            index=False

        )

        diagnostic = params.groupby(

            ["stations", "noise"]

        ).estimated_noise.agg(

            ["min", "median", "mean", "max"]

        )

        diagnostic.to_csv(

            out / "noise_estimation_diagnostics.csv"

        )

        print(
            "\n===== JANUARY ESTIMATED "
            "EFFECTIVE NOISE ====="
        )

        print(
            diagnostic.round(4).to_string()
        )

        print(

            "Upper-bound selections:",

            int(
                (
                    params.estimated_noise
                    == NOISE_GRID.max()
                ).sum()
            )

        )

    # Calculate model performance
    metrics = []

    for (count, noise, rep), g in merged.groupby(

        ["stations", "noise", "repetition"]

    ):

        for model in [

            f"B{i}" for i in range(11)

        ]:

            error = (

                g[model]
                - g.uba_pm25_ug_m3

            )

            ae = error.abs()

            coverage = np.nan

            width = np.nan

            score = np.nan

            if f"{model}_std" in g:

                half = (

                    1.96 * g[f"{model}_std"]

                )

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

            metrics.append((

                count,

                noise,

                rep,

                model,

                ae.mean(),

                np.sqrt(
                    (error**2).mean()
                ),

                error.mean(),

                coverage,

                width,

                score,

                int(
                    (g[model] < 0).sum()
                )

            ))

    metrics = pd.DataFrame(

        metrics,

        columns=[

            "stations",

            "noise",

            "repetition",

            "model",

            "MAE",

            "RMSE",

            "Bias",

            "Coverage_95",

            "Interval_Width",

            "Interval_Score",

            "Negative_Predictions"

        ]
    )

    summary = metrics.groupby(

        ["stations", "noise", "model"],

        as_index=False

    ).mean(

        numeric_only=True

    ).drop(

        columns="repetition"

    )

    # Paired comparisons
    p = metrics.pivot(

        index=[
            "stations",
            "noise",
            "repetition"
        ],

        columns="model",

        values="MAE"

    )

    paired = []

    for comparator in [

        "B2",

        "B4",

        "B5",

        "B7",

        "B8",

        "B9"

    ]:

        d = (

            p.B10 - p[comparator]

        ).rename(

            "difference"

        ).reset_index()

        result = d.groupby(

            ["stations", "noise"],

            as_index=False

        ).agg(

            B10_minus_baseline_MAE=(
                "difference",
                "mean"
            ),

            repetition_SD=(
                "difference",
                "std"
            ),

            B10_win_fraction=(
                "difference",
                lambda x: (x < -1e-10).mean()
            ),

            tie_fraction=(
                "difference",
                lambda x: (
                    x.abs() <= 1e-10
                ).mean()
            )

        )

        result["comparator"] = comparator

        paired.append(result)

    paired = pd.concat(

        paired,

        ignore_index=True

    )

    # Save experimental results
    dest = out / month

    dest.mkdir(exist_ok=True)

    merged.to_csv(

        dest / "predictions.csv",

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

        dest / "paired_comparisons.csv",

        index=False

    )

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
        "\n===== B10 NOMINAL 95% "
        "INTERVAL METRICS ====="
    )

    print(

        summary.loc[

            summary.model == "B10",

            [

                "stations",

                "noise",

                "Coverage_95",

                "Interval_Width",

                "Interval_Score"

            ]

        ].round(4).to_string(index=False)

    )

    print(
        "\n===== B10 VS B4 AND B5 ====="
    )

    print(

        paired[

            paired.comparator.isin(
                ["B4", "B5"]
            )

        ].round(4).to_string(index=False)

    )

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

    # January development
    jan = run_month(

        root,

        "january"

    )

    # Freeze estimated noise levels
    frozen = pd.read_csv(

        root

        / "results/unknown_noise"

        / "frozen_january_noise.csv"

    )

    # February temporal validation
    feb = run_month(

        root,

        "february",

        frozen

    )

    pd.concat(

        [jan, feb],

        ignore_index=True

    ).to_csv(

        root
        / "results/unknown_noise"
        / "two_month_summary.csv",

        index=False

    )

    print(
        "\nB10 completed. "
        "All previous results preserved."
    )

    print(

        "Results:",

        root / "results/unknown_noise"

    )


if __name__ == "__main__":

    main()
