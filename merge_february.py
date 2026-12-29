from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd
import xarray as xr


# ==========================================
# VALIDATION DIRECTORIES
# ==========================================

ROOT = Path(__file__).resolve().parent

FEB = ROOT / "validation" / "february_2025"

RAW = FEB / "data" / "raw"
PROCESSED = FEB / "data" / "processed"
FROZEN = FEB / "frozen_january"


# ==========================================
# EXTRACT CAMS ARCHIVE
# ==========================================

archive_path = RAW / "cams_pm25_february_2025.zip"

cams_path = RAW / "ENS_FORECAST.nc"

with zipfile.ZipFile(archive_path) as archive:

    with archive.open("ENS_FORECAST.nc") as source:

        with cams_path.open("wb") as destination:

            shutil.copyfileobj(
                source, destination
            )

print("CAMS archive extracted successfully.")


# ==========================================
# LOAD FEBRUARY UBA OBSERVATIONS
# ==========================================

uba = pd.read_csv(
    PROCESSED / "daily_pm25.csv"
)

metadata = pd.read_csv(
    PROCESSED / "station_metadata.csv"
)

folds = pd.read_csv(
    FROZEN / "station_folds.csv"
)

assert folds["station_code"].is_unique

assert len(folds) == 28

expected_stations = set(
    folds["station_code"]
)

february_stations = set(
    uba["station_code"]
)

missing_stations = (
    expected_stations - february_stations
)

new_stations = (
    february_stations - expected_stations
)

print("\n===== STATION VALIDATION =====")

print("Missing January stations:", missing_stations)
print("New February stations:", new_stations)

assert not missing_stations, (
    "Original station network is incomplete."
)

# Keep only original stations
uba = uba[
    uba["station_code"].isin(
        expected_stations
    )
].copy()

stations = metadata[
    metadata["station_code"].isin(
        expected_stations
    )
].copy()

assert len(stations) == 28

assert stations["station_code"].is_unique


# ==========================================
# VERIFY STATION COORDINATES
# ==========================================

coordinates_check = stations.merge(

    folds[
        [
            "station_code",
            "latitude",
            "longitude"
        ]
    ],

    on="station_code",

    suffixes=("_feb", "_jan"),

    validate="one_to_one"
)

assert np.allclose(

    coordinates_check["latitude_feb"],

    coordinates_check["latitude_jan"],

    atol=0.0001,
    rtol=0
)

assert np.allclose(

    coordinates_check["longitude_feb"],

    coordinates_check["longitude_jan"],

    atol=0.0001,
    rtol=0
)

print("Original station identities verified.")
print("Station coordinates verified.")


# ==========================================
# VALIDATE UBA DAILY OBSERVATIONS
# ==========================================

assert not uba.duplicated(
    ["station_code", "date_utc"]
).any()

assert uba["valid_hours"].between(
    18, 24
).all()

assert np.isfinite(
    uba["pm25_mean_ug_m3"]
).all()

assert (
    uba["pm25_mean_ug_m3"] >= 0
).all()

dates = pd.to_datetime(
    uba["date_utc"]
)

assert (
    (dates >= "2025-02-01")
    & (dates <= "2025-02-28")
).all()


# ==========================================
# LOAD AND VALIDATE CAMS FORECASTS
# ==========================================

with xr.open_dataset(

    cams_path,

    decode_times=False,

    decode_timedelta=False

) as ds:

    pm25 = ds["pm2p5_conc"]

    print("\n===== CAMS VALIDATION =====")

    print("Original shape:", pm25.shape)
    print("Time attributes:", ds.time.attrs)
    print("PM2.5 attributes:", pm25.attrs)

    assert pm25.shape == (
        672, 1, 30, 50
    )

    assert list(ds["level"].values) == [0]

    assert ds.time.attrs["units"] == "hours"

    assert "20250131" in str(
        ds.time.attrs
    )

    assert np.array_equal(

        ds.time.values,

        np.arange(24, 696)
    )

    units = pm25.attrs.get(
        "units", ""
    ).replace("μ", "µ")

    assert units == "µg/m3", units

    # Validate grid coordinates
    assert np.allclose(

        np.sort(ds.latitude.values),

        50.05 + np.arange(30) * 0.1,

        atol=0.0001,
        rtol=0
    )

    assert np.allclose(

        np.sort(ds.longitude.values),

        5.05 + np.arange(50) * 0.1,

        atol=0.0001,
        rtol=0
    )

    values = pm25.values

    assert np.isfinite(values).all()

    assert (values >= 0).all()

    print("Total CAMS values:", values.size)
    print("Missing values:", np.isnan(values).sum())
    print("Minimum:", values.min())
    print("Maximum:", values.max())
    print("Mean:", values.mean())


    # ======================================
    # CONVERT FORECAST VALID TIMES
    # ======================================

    timestamps = (

        pd.Timestamp("2025-01-31")

        + pd.to_timedelta(
            ds.time.values,
            unit="h"
        )
    )

    assert timestamps[0] == pd.Timestamp(
        "2025-02-01 00:00:00"
    )

    assert timestamps[-1] == pd.Timestamp(
        "2025-02-28 23:00:00"
    )

    print("First timestamp:", timestamps[0])
    print("Last timestamp:", timestamps[-1])

    pm25 = pm25.sel(level=0)

    pm25 = pm25.assign_coords(
        time=timestamps
    )


    # ======================================
    # CALCULATE DAILY CAMS AVERAGES
    # ======================================

    daily = pm25.resample(
        time="1D"
    ).mean(skipna=False)

    daily = daily.sortby(
        "latitude"
    ).sortby("longitude")

    station_codes = stations[
        "station_code"
    ].values

    latitude = xr.DataArray(

        stations["latitude"].values,

        dims="station_code",

        coords={
            "station_code": station_codes
        }
    )

    longitude = xr.DataArray(

        stations["longitude"].values,

        dims="station_code",

        coords={
            "station_code": station_codes
        }
    )


    # ======================================
    # BILINEAR SPATIAL INTERPOLATION
    # ======================================

    interpolated = daily.interp(

        latitude=latitude,

        longitude=longitude,

        method="linear"
    )

    cams = interpolated.to_dataframe(

        name="cams_pm25_ug_m3"

    ).reset_index()


# ==========================================
# MERGE THE TWO DATASETS
# ==========================================

cams["date_utc"] = cams[
    "time"
].dt.strftime("%Y-%m-%d")

cams = cams[

    [
        "station_code",
        "date_utc",
        "latitude",
        "longitude",
        "cams_pm25_ug_m3"
    ]
]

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
        "pm25_mean_ug_m3": "uba_pm25_ug_m3"
    }
)

assert len(merged) == len(uba)

assert not merged.isna().any().any()


# ==========================================
# SAVE FEBRUARY VALIDATION DATASET
# ==========================================

output = PROCESSED / "aerobayes_dataset.csv"

merged.to_csv(
    output,
    index=False
)

print("\n===== FEBRUARY MERGED DATASET =====")

print(merged.head())

print("\nTotal observations:", len(merged))

print(
    "Monitoring stations:",
    merged["station_code"].nunique()
)

print(
    "Missing values:",
    merged.isna().sum().sum()
)

print("\nFebruary dataset successfully saved!")

print(f"File: {output}")