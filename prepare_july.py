
from pathlib import Path
import datetime as dt
import hashlib
import json
import os
import shutil
import zipfile
import argparse

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

FIRST = "2025-07-01"

LAST = "2025-07-31"

REFERENCE = "2025-06-30"


# ==========================================
# FREEZE RESEARCH CONFIGURATION
# ==========================================

FREEZE = [

    "data/processed/station_folds.csv",

    "results/hyperparameter_optimisation/frozen_january_lengths.csv",

    "results/unknown_noise/frozen_january_noise.csv",

    "results/b10_calibration/frozen_january_factors.csv",

    "download_uba.py",

    "advanced_baselines.py",

    "hyperparameter_optimisation.py",

    "unknown_noise.py",

    "calibrate_b10.py",

    "gaussian_process.py",

    "mean_uncertainty_gp.py",

    "robustness_noise_aware.py",

    "spatial_baselines.py",

    "validate_february.py"

]


# ==========================================
# CAMS REQUEST
# ==========================================

REQUEST = {

    "variable": [
        "particulate_matter_2.5um"
    ],

    "model": [
        "ensemble"
    ],

    "level": [
        "0"
    ],

    "date": [
        "2025-06-30/2025-07-30"
    ],

    "type": [
        "forecast"
    ],

    "time": [
        "00:00"
    ],

    "leadtime_hour": [

        str(h)

        for h in range(24, 48)

    ],

    "data_format": "netcdf_zip",

    "area": [
        53, 5, 50, 10
    ]

}


def freeze_inputs(root, frozen):

    hashes = {}

    for relative in FREEZE:

        src = root / relative

        dest = frozen / relative

        if not src.is_file():

            raise FileNotFoundError(src)

        dest.parent.mkdir(

            parents=True,

            exist_ok=True

        )

        if dest.exists():

            if src.read_bytes() != dest.read_bytes():

                raise RuntimeError(

                    f"Frozen input changed: {relative}"

                )

        else:

            shutil.copy2(src, dest)

        hashes[relative] = hashlib.sha256(

            dest.read_bytes()

        ).hexdigest()

    manifest = frozen / "sha256_manifest.json"

    if manifest.exists():

        assert json.loads(
            manifest.read_text()
        ) == hashes

    else:

        manifest.write_text(

            json.dumps(
                hashes,
                indent=2
            )

        )

    print(

        "January parameters and "

        "model code frozen."

    )


# ==========================================
# DOWNLOAD JULY DATA
# ==========================================

def download_data(raw, processed):

    import certifi
    import cdsapi
    import download_uba as uba

    # Preserve SSL certificate verification.

    os.environ.setdefault(

        "SSL_CERT_FILE",

        certifi.where()

    )

    print(
        "\n===== JULY UBA DOWNLOAD ====="
    )

    uba.RAW = raw

    uba.OUT = processed

    uba.DATE_FROM = FIRST

    uba.DATE_TO = "2025-08-01"

    uba.FIRST = dt.date.fromisoformat(FIRST)

    uba.LAST = dt.date.fromisoformat(LAST)

    uba.main()

    print(
        "\n===== JULY CAMS DOWNLOAD ====="
    )

    archive = raw / "cams_pm25_july_2025.zip"

    request_file = raw / "cams_request.json"

    if request_file.exists():

        assert json.loads(

            request_file.read_text()

        ) == REQUEST

    else:

        request_file.write_text(

            json.dumps(
                REQUEST,
                indent=2
            )

        )

    if not archive.exists():

        partial = (

            raw

            / "cams_pm25_july_2025.partial.zip"

        )

        cdsapi.Client().retrieve(

            "cams-europe-air-quality-forecasts",

            REQUEST,

            str(partial)

        )

        with zipfile.ZipFile(partial) as z:

            assert z.testzip() is None

        partial.replace(archive)

    else:

        print(
            "CAMS archive already downloaded."
        )

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        print(

            "Archive members:",

            z.namelist()

        )


# ==========================================
# VALIDATE AND MERGE JULY DATA
# ==========================================

def merge_data(raw, processed, frozen):

    import xarray as xr

    folds = pd.read_csv(

        frozen

        / "data/processed/station_folds.csv"

    )

    uba = pd.read_csv(

        processed / "daily_pm25.csv"

    )

    metadata = pd.read_csv(

        processed / "station_metadata.csv"

    )

    assert folds.station_code.is_unique

    assert len(folds) == 28

    assert (

        folds.groupby("fold").size().to_dict()

        == {1: 7, 2: 7, 3: 7, 4: 7}

    )

    # Validate the original station network.

    expected = set(folds.station_code)

    missing = expected - set(uba.station_code)

    if missing:

        raise RuntimeError(

            f"Original stations missing in July: "

            f"{sorted(missing)}"

        )

    audit = pd.read_csv(

        processed / "station_audit.csv"

    )

    failed = audit[

        audit.station_code.isin(expected)

        & audit.fetch_error.notna()

        & audit.fetch_error.astype(str).ne("")

    ]

    if not failed.empty:

        raise RuntimeError(

            "Failed original station requests:\n"

            + failed.to_string(index=False)

        )

    uba = uba[

        uba.station_code.isin(expected)

    ].copy()

    stations = metadata[

        metadata.station_code.isin(expected)

    ].copy()

    assert stations.station_code.is_unique

    assert len(stations) == 28

    # Verify January and July coordinates.

    check = stations.merge(

        folds,

        on="station_code",

        suffixes=("_july", "_jan"),

        validate="one_to_one"

    )

    for name in [

        "latitude",

        "longitude"

    ]:

        np.testing.assert_allclose(

            check[f"{name}_july"],

            check[f"{name}_jan"],

            atol=0.0001,

            rtol=0

        )

    # Validate ground observations.

    assert not uba.duplicated(

        ["station_code", "date_utc"]

    ).any()

    assert uba.valid_hours.between(

        18, 24

    ).all()

    assert np.isfinite(

        uba.pm25_mean_ug_m3

    ).all()

    assert (

        uba.pm25_mean_ug_m3 >= 0

    ).all()

    dates = pd.to_datetime(uba.date_utc)

    assert dates.between(

        FIRST,

        LAST

    ).all()

    # Extract CAMS data.

    archive = raw / "cams_pm25_july_2025.zip"

    nc = raw / "ENS_FORECAST.nc"

    with zipfile.ZipFile(archive) as z:

        assert z.testzip() is None

        with z.open(

            "ENS_FORECAST.nc"

        ) as src, nc.open("wb") as dst:

            shutil.copyfileobj(src, dst)

    # Validate spatial and temporal dimensions.

    with xr.open_dataset(

        nc,

        decode_times=False,

        decode_timedelta=False

    ) as ds:

        pm25 = ds["pm2p5_conc"]

        assert pm25.dims == (

            "time",

            "level",

            "latitude",

            "longitude"

        )

        assert pm25.shape == (

            744, 1, 30, 50

        )

        assert list(ds.level.values) == [0]

        assert ds.time.attrs["units"] == "hours"

        assert "20250630" in str(ds.time.attrs)

        np.testing.assert_array_equal(

            ds.time.values,

            np.arange(24, 768)

        )

        assert (

            pm25.attrs["units"].replace("μ", "µ")

            == "µg/m3"

        )

        np.testing.assert_allclose(

            np.sort(ds.latitude.values),

            50.05 + np.arange(30) * 0.1,

            atol=0.0001,

            rtol=0

        )

        np.testing.assert_allclose(

            np.sort(ds.longitude.values),

            5.05 + np.arange(50) * 0.1,

            atol=0.0001,

            rtol=0

        )

        assert np.isfinite(pm25.values).all()

        assert (pm25.values >= 0).all()

        # Convert forecast valid times.

        times = (

            pd.Timestamp(REFERENCE)

            + pd.to_timedelta(

                ds.time.values,

                unit="h"

            )

        )

        np.testing.assert_array_equal(

            times,

            pd.date_range(

                FIRST,

                LAST + " 23:00:00",

                freq="h"

            )

        )

        # Generate daily CAMS averages.

        daily = pm25.sel(

            level=0

        ).assign_coords(

            time=times

        )

        daily = daily.resample(

            time="1D"

        ).mean(skipna=False)

        daily = daily.sortby(

            "latitude"

        ).sortby("longitude")

        codes = stations.station_code.to_numpy()

        lats = xr.DataArray(

            stations.latitude.to_numpy(),

            dims="station_code",

            coords={
                "station_code": codes
            }

        )

        lons = xr.DataArray(

            stations.longitude.to_numpy(),

            dims="station_code",

            coords={
                "station_code": codes
            }

        )

        # Bilinear interpolation.

        cams = daily.interp(

            latitude=lats,

            longitude=lons,

            method="linear"

        )

        cams = cams.to_dataframe(

            name="cams_pm25_ug_m3"

        ).reset_index()

    # Merge UBA and CAMS.

    cams["date_utc"] = (

        cams.time.dt.strftime("%Y-%m-%d")

    )

    cams = cams[[

        "station_code",

        "date_utc",

        "latitude",

        "longitude",

        "cams_pm25_ug_m3"

    ]]

    merged = uba.merge(

        cams,

        on=[
            "station_code",
            "date_utc"
        ],

        how="left",

        validate="one_to_one"

    )

    merged = merged.rename(

        columns={

            "pm25_mean_ug_m3":

            "uba_pm25_ug_m3"

        }

    )

    assert len(merged) == len(uba)

    assert not merged.isna().any().any()

    assert merged.station_code.nunique() == 28

    assert merged.date_utc.nunique() == 31

    output = (

        processed / "aerobayes_dataset.csv"

    )

    merged.to_csv(

        output,

        index=False

    )

    # Save reproducibility diagnostics.

    audit_summary = {

        "stations": int(

            merged.station_code.nunique()

        ),

        "days": int(

            merged.date_utc.nunique()

        ),

        "eligible_station_days": len(merged),

        "possible_station_days": 28 * 31,

        "missing_station_days": (

            28 * 31 - len(merged)

        ),

        "missing_merged_values": int(

            merged.isna().sum().sum()

        ),

        "first_day": str(

            merged.date_utc.min()

        ),

        "last_day": str(

            merged.date_utc.max()

        ),

        "CAMS_hourly_grid_values": (

            744 * 30 * 50

        )

    }

    (

        processed / "merge_audit.json"

    ).write_text(

        json.dumps(

            audit_summary,

            indent=2

        )

    )

    print(
        "\n===== JULY MERGED DATASET ====="
    )

    print(

        merged.head().to_string(index=False)

    )

    print(

        json.dumps(

            audit_summary,

            indent=2

        )

    )

    print("Saved:", output)


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--merge-only",

        action="store_true"

    )

    args = parser.parse_args()

    target = (

        ROOT / "validation/july_2025"

    )

    raw = target / "data/raw"

    processed = target / "data/processed"

    frozen = target / "frozen_january"

    for directory in [

        raw,

        processed,

        frozen

    ]:

        directory.mkdir(

            parents=True,

            exist_ok=True

        )

    freeze_inputs(ROOT, frozen)

    if not args.merge_only:

        download_data(

            raw,

            processed

        )

    merge_data(

        raw,

        processed,

        frozen

    )

    print(

        "\nJuly acquisition and merge completed."

    )

    print(

        "January and February results "

        "remain unchanged."

    )


if __name__ == "__main__":

    main()
