
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

JULY = ROOT / "validation/july_2025"

FROZEN = JULY / "frozen_january"

OUTPUT = JULY / "results"

COUNTS = [5, 10, 15, 21]

NOISES = [0.0, 2.0, 5.0]

REPETITIONS = 10

MODELS = [f"B{i}" for i in range(11)]

GP_MODELS = [
    "B3", "B4", "B5", "B6",
    "B8", "B9", "B10"
]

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
# VERIFY FROZEN PARAMETERS
# ==========================================

def verify_frozen(frozen):

    manifest = json.loads(
        (frozen / "sha256_manifest.json").read_text()
    )

    required = [
        "data/processed/station_folds.csv",
        "results/hyperparameter_optimisation/frozen_january_lengths.csv",
        "results/unknown_noise/frozen_january_noise.csv",
        "results/b10_calibration/frozen_january_factors.csv",
        "advanced_baselines.py",
        "hyperparameter_optimisation.py",
        "calibrate_b10.py"
    ]

    assert set(required).issubset(manifest)

    for relative, expected_hash in manifest.items():

        actual_hash = hashlib.sha256(
            (frozen / relative).read_bytes()
        ).hexdigest()

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Frozen file mismatch: {relative}"
            )

    print("Frozen January configuration verified.")


def parameter_lookup(df, column):

    assert len(df) == 480
    assert not df.duplicated(SCENARIO).any()

    lookup = {
        (int(f), int(r), int(c), float(s)): float(v)

        for f, r, c, s, v in df[
            SCENARIO + [column]
        ].itertuples(index=False, name=None)
    }

    assert set(lookup) == {
        (f, r, c, s)
        for f in range(1, 5)
        for r in range(REPETITIONS)
        for c in COUNTS
        for s in NOISES
    }

    assert np.isfinite(
        list(lookup.values())
    ).all()

    return lookup


# ==========================================
# SEASONAL PREDICTION EXPERIMENT
# ==========================================

def run_predictions(
    data,
    lengths,
    estimated_noise,
    month_number
):

    from hyperparameter_optimisation import (
        coordinates,
        predict
    )

    from advanced_baselines import (
        idw,
        ordinary_kriging
    )

    rows = []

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

            for date, g in test.groupby("date_utc")
        }

        for rep in range(REPETITIONS):

            # Same station selections as January
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [2025, fold, rep]
                )
            )

            order = rng.permutation(stations)

            # Independent July noise draws
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [2025, month_number, fold, rep]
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

                days = dict(
                    tuple(selected.groupby("date_utc"))
                )

                for noise in NOISES:

                    key = (
                        fold,
                        rep,
                        count,
                        noise
                    )

                    length = lengths[key]

                    tau = estimated_noise[key]

                    for date, (
                        xt,
                        cams,
                        actual,
                        codes
                    ) in tests.items():

                        if date not in days:
                            raise RuntimeError(
                                f"No visible stations: "
                                f"{fold}, {rep}, "
                                f"{count}, {date}"
                            )

                        g = days[date]

                        x = coordinates(g)

                        d = cdist(x, x)

                        dc = cdist(x, xt)

                        y = (
                            g.uba_pm25_ug_m3.to_numpy()
                            + noise
                            * g.random_noise.to_numpy()
                        )

                        residual = (
                            y
                            - g.cams_pm25_ug_m3.to_numpy()
                        )

                        # =========================
                        # B0: Raw CAMS
                        # =========================

                        b0 = cams

                        # =========================
                        # B1: Station mean
                        # =========================

                        b1 = np.full(
                            len(codes),
                            y.mean()
                        )

                        # =========================
                        # B2: CAMS bias correction
                        # =========================

                        b2 = np.maximum(
                            cams + residual.mean(),
                            0.0
                        )

                        # =========================
                        # B3: Single-fidelity GP
                        # =========================

                        b3, s3 = predict(
                            d, dc, y, 0.0, 40.0
                        )

                        # =========================
                        # B4: Residual GP
                        # =========================

                        p4, s4 = predict(
                            d, dc, residual, 0.0, 40.0
                        )

                        b4 = cams + p4

                        # =========================
                        # B5: Known-noise GP
                        # =========================

                        p5, s5 = predict(
                            d, dc, residual, noise, 40.0
                        )

                        b5 = cams + p5

                        # =========================
                        # B6: Noise-aware ground GP
                        # =========================

                        b6, s6 = predict(
                            d, dc, y, noise, 40.0
                        )

                        # =========================
                        # B7: Residual IDW
                        # =========================

                        b7 = cams + idw(
                            x, residual, xt
                        )

                        # =========================
                        # B8: Ordinary kriging
                        # =========================

                        p8, s8, b4_check, gls = (
                            ordinary_kriging(
                                x,
                                residual,
                                xt
                            )
                        )

                        b8 = cams + p8

                        np.testing.assert_allclose(
                            p4,
                            b4_check,
                            rtol=1e-8,
                            atol=1e-8
                        )

                        # =========================
                        # B9: Optimised kernel
                        # =========================

                        p9, s9 = predict(
                            d,
                            dc,
                            residual,
                            noise,
                            length
                        )

                        b9 = cams + p9

                        # =========================
                        # B10: Estimated-noise GP
                        # =========================

                        p10, s10 = predict(
                            d,
                            dc,
                            residual,
                            tau,
                            40.0
                        )

                        b10 = cams + p10

                        # =========================
                        # Mathematical consistency
                        # =========================

                        if noise == 0:

                            np.testing.assert_allclose(
                                b4, b5, atol=1e-8
                            )

                            np.testing.assert_allclose(
                                b3, b6, atol=1e-8
                            )

                        if tau == noise:

                            np.testing.assert_allclose(
                                b10, b5, atol=1e-8
                            )

                            np.testing.assert_allclose(
                                s10, s5, atol=1e-8
                            )

                        vals = [
                            b0, b1, b2, b3,
                            b4, b5, b6, b7,
                            b8, b9, b10,
                            s3, s4, s5, s6,
                            s8, s9, s10
                        ]

                        rows.extend(

                            (
                                code,
                                date,
                                fold,
                                rep,
                                count,
                                noise,
                                obs,
                                len(g),
                                length,
                                tau,
                                gls,
                                *preds
                            )

                            for code, obs, preds in zip(
                                codes,
                                actual,
                                zip(*vals)
                            )

                        )

            print(
                f"Month {month_number:02d} | "
                f"Fold {fold}/4 | "
                f"Repetition {rep+1}/10",
                flush=True
            )

    cols = KEYS + [
        "uba_pm25_ug_m3",
        "available_today",
        "B9_length_km",
        "B10_estimated_noise",
        "B8_gls_mean_residual"
    ] + MODELS + [
        f"{m}_std" for m in GP_MODELS
    ]

    out = pd.DataFrame(
        rows,
        columns=cols
    )

    assert len(out) == len(data) * 120

    assert not out.duplicated(KEYS).any()

    assert np.isfinite(
        out[
            MODELS
            + [f"{m}_std" for m in GP_MODELS]
        ]
    ).all().all()

    assert (
        out[[f"{m}_std" for m in GP_MODELS]] > 0
    ).all().all()

    assert out.available_today.between(
        1, out.stations
    ).all()

    assert out.groupby(
        ["stations", "noise", "repetition"]
    ).size().eq(len(data)).all()

    print(
        f"Verified {len(out):,} prediction rows."
    )

    return out


# ==========================================
# POINT AND NOMINAL INTERVAL EVALUATION
# ==========================================

def evaluate_point_and_nominal(df, output):

    metrics = []

    for (count, noise, rep), g in df.groupby(
        ["stations", "noise", "repetition"]
    ):

        actual = g.uba_pm25_ug_m3.to_numpy()

        for model in MODELS:

            prediction = g[model].to_numpy()

            error = prediction - actual

            ae = np.abs(error)

            coverage = np.nan
            width = np.nan
            score = np.nan

            if model in GP_MODELS:

                half = (
                    1.96
                    * g[f"{model}_std"].to_numpy()
                )

                coverage = np.mean(
                    ae <= half
                )

                width = np.mean(
                    2 * half
                )

                score = np.mean(
                    2 * half
                    + 40 * np.maximum(
                        ae - half, 0
                    )
                )

            metrics.append((
                count,
                noise,
                rep,
                model,
                ae.mean(),
                np.sqrt(np.mean(error**2)),
                error.mean(),
                coverage,
                width,
                score,
                int((prediction < 0).sum())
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

    ).drop(columns="repetition")

    # ======================================
    # PAIRED MODEL COMPARISONS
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

    paired = []

    for comparator in [
        "B0", "B2", "B4", "B5",
        "B7", "B8", "B9"
    ]:

        d = (
            p.B10 - p[comparator]
        ).rename(
            "difference"
        ).reset_index()

        table = d.groupby(

            ["stations", "noise"],

            as_index=False

        ).agg(

            B10_minus_baseline_MAE=(
                "difference", "mean"
            ),

            repetition_SD=(
                "difference", "std"
            ),

            B10_win_fraction=(
                "difference",
                lambda x: (x < -1e-10).mean()
            ),

            tie_fraction=(
                "difference",
                lambda x: (x.abs() <= 1e-10).mean()
            )

        )

        table["comparator"] = comparator

        paired.append(table)

    paired = pd.concat(
        paired,
        ignore_index=True
    )

    # Save experimental results

    df.to_csv(
        output / "predictions.csv",
        index=False
    )

    metrics.to_csv(
        output / "repetition_metrics.csv",
        index=False
    )

    summary.to_csv(
        output / "summary.csv",
        index=False
    )

    paired.to_csv(
        output / "paired_comparisons.csv",
        index=False
    )

    print("\n===== JULY MAE (µg/m³) =====")

    print(
        summary.pivot(
            index=["stations", "noise"],
            columns="model",
            values="MAE"
        ).reindex(
            columns=MODELS
        ).round(4).to_string()
    )

    print("\n===== JULY B10 VS B4, B5, B8 =====")

    print(
        paired[
            paired.comparator.isin(
                ["B4", "B5", "B8"]
            )
        ].round(4).to_string(index=False)
    )

    return summary


# ==========================================
# MAIN
# ==========================================

def main():

    verify_frozen(FROZEN)

    # Import frozen code rather than potentially
    # modified development files.

    sys.path.insert(0, str(FROZEN))

    from calibrate_b10 import evaluate

    lengths = parameter_lookup(

        pd.read_csv(
            FROZEN
            / "results/hyperparameter_optimisation"
            / "frozen_january_lengths.csv"
        ),

        "length_km"

    )

    noise = parameter_lookup(

        pd.read_csv(
            FROZEN
            / "results/unknown_noise"
            / "frozen_january_noise.csv"
        ),

        "estimated_noise"

    )

    factors = pd.read_csv(
        FROZEN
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
        for m in ["B5", "B8", "B10"]
        for c in COUNTS
    }

    assert np.isfinite(
        factors["quantile"]
    ).all()

    assert (
        factors["quantile"] > 0
    ).all()

    # Load July observations

    data = pd.read_csv(
        JULY
        / "data/processed"
        / "aerobayes_dataset.csv"
    )

    folds = pd.read_csv(
        FROZEN
        / "data/processed"
        / "station_folds.csv"
    )

    assert len(data) == 857

    assert set(data.station_code) == set(
        folds.station_code
    )

    assert data.date_utc.str.startswith(
        "2025-07"
    ).all()

    assert data.date_utc.nunique() == 31

    assert not data.duplicated(
        ["station_code", "date_utc"]
    ).any()

    data = data.merge(

        folds[
            ["station_code", "fold"]
        ],

        on="station_code",

        validate="many_to_one"

    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Execute eleven models

    predictions = run_predictions(
        data,
        lengths,
        noise,
        7
    )

    summary = evaluate_point_and_nominal(
        predictions,
        OUTPUT
    )

    # ======================================
    # APPLY FROZEN UNCERTAINTY CALIBRATION
    # ======================================

    calibration_output = (
        OUTPUT / "calibration"
    )

    calibration_output.mkdir(
        exist_ok=True
    )

    calibrated = evaluate(
        predictions,
        factors,
        "july",
        calibration_output
    )

    # ======================================
    # COMBINE ALL THREE MONTHS
    # ======================================

    old_point = pd.read_csv(
        ROOT
        / "results/unknown_noise"
        / "two_month_summary.csv"
    )

    pd.concat(

        [
            old_point,
            summary.assign(month="july")
        ],

        ignore_index=True

    ).to_csv(

        OUTPUT / "three_month_point_summary.csv",

        index=False

    )

    old_interval = pd.read_csv(
        ROOT
        / "results/b10_calibration"
        / "two_month_summary.csv"
    )

    pd.concat(

        [old_interval, calibrated],

        ignore_index=True

    ).to_csv(

        OUTPUT / "three_month_interval_summary.csv",

        index=False

    )

    print(
        "\nJuly seasonal validation completed."
    )

    print(
        "All January parameters and "
        "prior results preserved."
    )

    print("Results:", OUTPUT)


if __name__ == "__main__":

    main()
