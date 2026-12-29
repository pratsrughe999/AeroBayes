import pandas as pd
import numpy as np
import xarray as xr

# 1. Load UBA daily observations
uba = pd.read_csv("data/processed/daily_pm25.csv")

metadata = pd.read_csv(
    "data/processed/station_metadata.csv"
)

# 2. Select stations with valid observations
codes = uba["station_code"].unique()

stations = metadata[
    metadata["station_code"].isin(codes)
].copy()

assert stations["station_code"].is_unique
assert set(stations["station_code"]) == set(codes)

print("Monitoring stations:", len(stations))

# 3. Load CAMS forecasts
with xr.open_dataset(
    "data/raw/cams/ENS_FORECAST.nc",
    decode_times=False,
    decode_timedelta=False
) as ds:

    # Validate the complete hourly time axis
    assert ds.time.attrs["units"] == "hours"
    assert np.array_equal(
        ds.time.values, np.arange(24, 768)
    )

    # Convert forecast times into UTC dates
    timestamps = (
        pd.Timestamp("2024-12-31")
        + pd.to_timedelta(ds.time.values, unit="h")
    )

    pm25 = ds["pm2p5_conc"].sel(level=0)

    pm25 = pm25.assign_coords(time=timestamps)

    # 4. Calculate daily CAMS averages
    daily = pm25.resample(time="1D").mean(
        skipna=False
    )

    daily = daily.sortby("latitude").sortby("longitude")

    # 5. Define monitoring station locations
    station_coords = stations["station_code"].values

    latitude = xr.DataArray(
        stations["latitude"].values,
        dims="station_code",
        coords={"station_code": station_coords}
    )

    longitude = xr.DataArray(
        stations["longitude"].values,
        dims="station_code",
        coords={"station_code": station_coords}
    )

    # 6. Perform bilinear interpolation
    interpolated = daily.interp(
        latitude=latitude,
        longitude=longitude,
        method="linear"
    )

    # 7. Convert CAMS data into a table
    cams = interpolated.to_dataframe(
        name="cams_pm25_ug_m3"
    ).reset_index()

cams["date_utc"] = cams["time"].dt.strftime("%Y-%m-%d")

cams = cams[
    [
        "station_code",
        "date_utc",
        "latitude",
        "longitude",
        "cams_pm25_ug_m3"
    ]
]

# 8. Combine actual and predicted pollution
merged = uba.merge(
    cams,
    on=["station_code", "date_utc"],
    how="left",
    validate="one_to_one"
)

merged = merged.rename(
    columns={"pm25_mean_ug_m3": "uba_pm25_ug_m3"}
)

# 9. Validate merged dataset
print("\n===== MERGED DATASET =====")
print(merged.head())

print("\nTotal observations:", len(merged))
print("Unique stations:", merged["station_code"].nunique())
print("Missing values:")
print(merged.isna().sum())

if merged["cams_pm25_ug_m3"].isna().any():
    raise ValueError("Some CAMS values could not be matched.")

# 10. Save the integrated dataset
merged.to_csv(
    "data/processed/aerobayes_dataset.csv",
    index=False
)

print("\nDataset successfully saved!")