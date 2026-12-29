
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist


# ==========================================
# EXPERIMENTAL SETTINGS
# ==========================================

COUNTS = [5, 10, 15, 21]

NOISES = [0.0, 2.0, 5.0]

REPETITIONS = 10

LENGTHS = np.array([
    10., 20., 30., 40., 60., 80., 100.
])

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


# ==========================================
# COORDINATE CONVERSION
# ==========================================

def coordinates(frame):

    x = (
        (frame.longitude.to_numpy() - 7.5)
        * 111.32
        * np.cos(np.deg2rad(51.5))
    )

    y = (
        (frame.latitude.to_numpy() - 51.5)
        * 110.57
    )

    return np.column_stack((x, y))


# ==========================================
# SIGNAL AND NOISE PARAMETERS
# ==========================================

def signal_parameters(residual, noise):

    n = len(residual)

    variance = max(
        float(np.var(residual))
        - (1 - 1 / n) * noise ** 2,
        1.0
    )

    return (
        residual.mean(),
        variance,
        0.1 * variance
    )


# ==========================================
# MATERN 3/2 COVARIANCE
# ==========================================

def matern(distance, length, variance):

    z = np.sqrt(3.0) * distance / length

    return (
        variance
        * (1.0 + z)
        * np.exp(-z)
    )


# ==========================================
# TRAINING-ONLY LENGTH SCALE OPTIMISATION
# ==========================================

def select_length(days, noise):

    scores = np.zeros(len(LENGTHS))

    observations = 0

    for d_train, _, residual, _, _, _, _ in days:

        n = len(residual)

        mean, variance, nugget = (
            signal_parameters(residual, noise)
        )

        z = residual - mean

        K = matern(
            d_train[None, :, :],
            LENGTHS[:, None, None],
            variance
        )

        K += (
            nugget
            + noise ** 2
            + 1e-8
        ) * np.eye(n)[None, :, :]

        # Cholesky decomposition
        L = np.linalg.cholesky(K)

        rhs = np.broadcast_to(
            z[None, :, None],
            (len(LENGTHS), n, 1)
        )

        white = np.linalg.solve(
            L,
            rhs
        )[:, :, 0]

        # Gaussian negative log likelihood
        scores += 0.5 * (

            np.sum(
                white ** 2,
                axis=1
            )

            + 2 * np.log(
                np.diagonal(
                    L,
                    axis1=1,
                    axis2=2
                )
            ).sum(axis=1)

            + n * np.log(2 * np.pi)
        )

        observations += n

    scores /= observations

    # Deterministic tie-breaking
    best = min(

        range(len(LENGTHS)),

        key=lambda i: (
            round(float(scores[i]), 12),
            abs(LENGTHS[i] - 40),
            LENGTHS[i]
        )
    )

    return float(LENGTHS[best]), scores


# ==========================================
# NOISE-AWARE GP PREDICTION
# ==========================================

def predict(
    d_train,
    d_cross,
    residual,
    noise,
    length
):

    n = len(residual)

    mean, variance, nugget = (
        signal_parameters(
            residual,
            noise
        )
    )

    K = matern(
        d_train,
        length,
        variance
    )

    K += (
        nugget
        + noise ** 2
        + 1e-8
    ) * np.eye(n)

    k = matern(
        d_cross,
        length,
        variance
    )

    factor = cho_factor(K)

    prediction = (
        mean
        + k.T @ cho_solve(
            factor,
            residual - mean
        )
    )

    v = cho_solve(
        factor,
        k
    )

    std = np.sqrt(
        np.maximum(
            variance
            + nugget
            - np.sum(k * v, axis=0),
            1e-10
        )
    )

    return prediction, std


# ==========================================
# LOAD DATASETS
# ==========================================

def load_month(root, month):

    if month == "january":

        data_path = (
            root
            / "data/processed/aerobayes_dataset.csv"
        )

        fold_path = (
            root
            / "data/processed/station_folds.csv"
        )

    else:

        feb = (
            root
            / "validation/february_2025"
        )

        data_path = (
            feb
            / "data/processed/aerobayes_dataset.csv"
        )

        fold_path = (
            feb
            / "frozen_january/station_folds.csv"
        )

    data = pd.read_csv(data_path)

    folds = pd.read_csv(fold_path)

    data = data.merge(

        folds[["station_code", "fold"]],

        on="station_code",

        validate="many_to_one"
    )

    assert data.station_code.nunique() == 28

    assert set(data.fold) == {1, 2, 3, 4}

    assert not data.duplicated([
        "station_code",
        "date_utc"
    ]).any()

    expected = (
        "2025-01"
        if month == "january"
        else "2025-02"
    )

    assert data.date_utc.str.startswith(
        expected
    ).all()

    archived = pd.read_csv(

        root
        / "results/advanced_baselines"
        / month
        / "predictions.csv"
    )

    assert not archived.duplicated(KEYS).any()

    return data, archived


# ==========================================
# MONTHLY EXPERIMENT
# ==========================================

def experiment(
    root,
    month,
    parameters=None
):

    data, archived = load_month(
        root,
        month
    )

    output = (
        root
        / "results/hyperparameter_optimisation"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []
    settings = []
    candidate_rows = []

    january = month == "january"

    if not january:

        assert parameters is not None

        lookup = {

            (int(f), int(r), int(c), float(s)): float(l)

            for f, r, c, s, l in parameters[
                SCENARIO + ["length_km"]
            ].itertuples(
                index=False,
                name=None
            )
        }

        assert len(lookup) == 480

    # ======================================
    # SPATIAL CROSS-VALIDATION
    # ======================================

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

        tests = {}

        for date, g in test.groupby("date_utc"):

            tests[date] = (

                coordinates(g),

                g.cams_pm25_ug_m3.to_numpy(),

                g.uba_pm25_ug_m3.to_numpy(),

                g.station_code.to_numpy()
            )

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

                    (
                        xt,
                        cams_t,
                        actual,
                        station_t
                    ) = tests[date]

                    blocks.append((

                        cdist(x, x),

                        cdist(x, xt),

                        (
                            g.uba_pm25_ug_m3.to_numpy()
                            - g.cams_pm25_ug_m3.to_numpy()
                        ),

                        g.random_noise.to_numpy(),

                        cams_t,

                        actual,

                        station_t,

                        date
                    ))

                assert len(blocks) == len(tests)

                for noise in NOISES:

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

                    key = (
                        fold,
                        rep,
                        count,
                        noise
                    )

                    # ======================
                    # JANUARY OPTIMISATION
                    # ======================

                    if january:

                        length, scores = (
                            select_length(
                                days,
                                noise
                            )
                        )

                        settings.append((

                            *key,

                            length,

                            float(np.min(scores))
                        ))

                        candidate_rows.extend(

                            (
                                *key,
                                float(l),
                                float(s)
                            )

                            for l, s in zip(
                                LENGTHS,
                                scores
                            )
                        )

                    # ======================
                    # FEBRUARY VALIDATION
                    # ======================

                    else:

                        length = lookup[key]

                    # ======================
                    # MODEL PREDICTIONS
                    # ======================

                    for (
                        d,
                        dc,
                        residual,
                        cams,
                        actual,
                        codes,
                        date
                    ) in days:

                        # Reproduce original B5
                        p5, s5 = predict(

                            d,
                            dc,
                            residual,
                            noise,
                            40.0
                        )

                        # B9 with selected length scale
                        if length == 40.0:

                            p9, s9 = p5, s5

                        else:

                            p9, s9 = predict(

                                d,
                                dc,
                                residual,
                                noise,
                                length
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
                                length,
                                c + b5,
                                sd5,
                                c + b9,
                                sd9
                            )

                            for (
                                code,
                                y,
                                c,
                                b5,
                                sd5,
                                b9,
                                sd9
                            ) in zip(

                                codes,
                                actual,
                                cams,
                                p5,
                                s5,
                                p9,
                                s9
                            )
                        )

            print(

                f"{month.capitalize()} | "
                f"Fold {fold}/4 | "
                f"Repetition {rep + 1}/10",

                flush=True
            )

    # ======================================
    # COMBINE PREDICTIONS
    # ======================================

    new = pd.DataFrame(

        rows,

        columns=KEYS + [

            "available_today_replay",
            "actual_replay",
            "B9_length_km",
            "B5_replay",
            "B5_std_replay",
            "B9",
            "B9_std"
        ]
    )

    assert (
        len(new)
        == len(archived)
        == len(data) * 120
    )

    assert not new.duplicated(KEYS).any()

    combined = archived.merge(

        new,

        on=KEYS,

        how="outer",

        validate="one_to_one",

        indicator=True
    )

    assert (
        combined["_merge"] == "both"
    ).all()

    # ======================================
    # VERIFY ORIGINAL B5
    # ======================================

    check_columns = {

        "available_today_replay": "available_today",

        "actual_replay": "uba_pm25_ug_m3",

        "B5_replay": "B5",

        "B5_std_replay": "B5_std"
    }

    for replay, saved in check_columns.items():

        np.testing.assert_allclose(

            combined[replay],

            combined[saved],

            rtol=1e-8,

            atol=1e-8
        )

    combined = combined.drop(

        columns=[
            "_merge",
            *check_columns
        ]
    )

    assert np.isfinite(

        combined[
            ["B9", "B9_std"]
        ]

    ).all().all()

    assert (
        combined.B9_std > 0
    ).all()

    same = (
        combined.B9_length_km == 40.0
    )

    np.testing.assert_allclose(

        combined.loc[same, "B9"],

        combined.loc[same, "B5"],

        rtol=1e-8,

        atol=1e-8
    )

    print(
        f"\nVerified {len(combined):,} rows."
    )

    print(
        "Archived B5 predictions and "
        "standard deviations reproduced."
    )

    # ======================================
    # FREEZE JANUARY HYPERPARAMETERS
    # ======================================

    if january:

        parameters = pd.DataFrame(

            settings,

            columns=SCENARIO + [

                "length_km",

                "training_nll_per_observation"
            ]
        )

        assert len(parameters) == 480

        assert not parameters.duplicated(
            SCENARIO
        ).any()

        parameters.to_csv(

            output
            / "frozen_january_lengths.csv",

            index=False
        )

        pd.DataFrame(

            candidate_rows,

            columns=SCENARIO + [

                "candidate_length_km",

                "training_nll_per_observation"
            ]

        ).to_csv(

            output
            / "january_candidate_scores.csv",

            index=False
        )

        print(
            "\n===== JANUARY TRAINING-SELECTED "
            "LENGTH SCALES ====="
        )

        print(

            parameters.groupby(
                ["stations", "noise"]
            ).length_km.agg(
                ["min", "median", "max"]
            ).to_string()
        )

    # ======================================
    # EVALUATION METRICS
    # ======================================

    metrics = []

    for (count, noise, rep), g in combined.groupby(

        [
            "stations",
            "noise",
            "repetition"
        ]
    ):

        for model in [

            f"B{i}"
            for i in range(10)
        ]:

            e = (
                g[model]
                - g.uba_pm25_ug_m3
            )

            ae = e.abs()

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
                    (e ** 2).mean()
                ),

                e.mean(),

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

        [
            "stations",
            "noise",
            "model"
        ],

        as_index=False

    ).mean(
        numeric_only=True
    ).drop(
        columns="repetition"
    )

    # ======================================
    # PAIRED B9 VS B5 COMPARISON
    # ======================================

    p = metrics.pivot(

        index=[
            "stations",
            "noise",
            "repetition"
        ],

        columns="model",

        values="MAE"
    )

    delta = (
        p.B9 - p.B5
    ).rename(
        "B9_minus_B5_MAE"
    ).reset_index()

    paired = delta.groupby(

        ["stations", "noise"],

        as_index=False

    ).agg(

        B9_minus_B5_MAE=(
            "B9_minus_B5_MAE",
            "mean"
        ),

        repetition_SD=(
            "B9_minus_B5_MAE",
            "std"
        ),

        B9_win_fraction=(
            "B9_minus_B5_MAE",
            lambda x: (x < -1e-10).mean()
        ),

        tie_fraction=(
            "B9_minus_B5_MAE",
            lambda x: (
                x.abs() <= 1e-10
            ).mean()
        )
    )

    # ======================================
    # SAVE RESULTS
    # ======================================

    dest = output / month

    dest.mkdir(exist_ok=True)

    combined.to_csv(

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

        dest / "paired_B9_vs_B5.csv",

        index=False
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print(

        f"\n===== "
        f"{month.upper()} — MAE ====="
    )

    print(

        summary.pivot(

            index=[
                "stations",
                "noise"
            ],

            columns="model",

            values="MAE"

        ).round(4).to_string()
    )

    print("\n===== B9 vs B5 =====")

    print(
        paired.round(4).to_string(
            index=False
        )
    )

    print(
        f"\nResults saved in: {dest}"
    )

    return (

        parameters,

        summary.assign(month=month)
    )


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--project-root",

        type=Path,

        default=Path(__file__).resolve().parent
    )

    args = parser.parse_args()

    root = args.project_root.resolve()

    # January development
    _, jan = experiment(
        root,
        "january"
    )

    # Reload frozen January parameters
    frozen = pd.read_csv(

        root

        / "results/hyperparameter_optimisation"

        / "frozen_january_lengths.csv"
    )

    # February validation
    _, feb = experiment(

        root,

        "february",

        frozen
    )

    pd.concat(

        [jan, feb],

        ignore_index=True

    ).to_csv(

        root

        / "results/hyperparameter_optimisation"

        / "two_month_summary.csv",

        index=False
    )

    print(
        "\nB9 experiment completed."
    )

    print(
        "Original B0-B8 results preserved."
    )


if __name__ == "__main__":
    main()
