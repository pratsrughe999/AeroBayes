import xarray as xr
import numpy as np

path = "data/raw/cams/ENS_FORECAST.nc"

with xr.open_dataset(
    path,
    decode_times=False,
    decode_timedelta=False
) as ds:

    pm25 = ds["pm2p5_conc"].values

    print("\n===== TIME VALIDATION =====")

    print("Time attributes:", ds.time.attrs)
    print("First 5 times:", ds.time.values[:5])
    print("Last 5 times:", ds.time.values[-5:])
    print("Time bounds:", ds.time_bounds.values[:3])

    print("\n===== SPATIAL VALIDATION =====")

    for name in ["latitude", "longitude"]:

        coord = ds[name].values

        print(f"\n{name}:")
        print("Minimum:", coord.min())
        print("Maximum:", coord.max())
        print("Grid spacing:", np.abs(np.diff(coord)).mean())

    print("\n===== DATA QUALITY =====")

    print("Total values:", pm25.size)
    print("Missing values:", np.isnan(pm25).sum())
    print("Non-finite values:", (~np.isfinite(pm25)).sum())
    print("Negative values:", (pm25 < 0).sum())
    print("Minimum PM2.5:", np.nanmin(pm25))
    print("Maximum PM2.5:", np.nanmax(pm25))
    print("Mean PM2.5:", np.nanmean(pm25))
    print("Units:", ds.pm2p5_conc.attrs.get("units"))

    print("\n===== METADATA =====")
    print(ds.attrs)