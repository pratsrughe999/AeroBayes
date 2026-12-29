import xarray as xr

file_path = "data/raw/cams/ENS_FORECAST.nc"

with xr.open_dataset(file_path) as ds:

    print("\n===== DATASET OVERVIEW =====")
    print(ds)

    print("\n===== DIMENSIONS =====")
    for name, size in ds.sizes.items():
        print(name, size)

    print("\n===== COORDINATES =====")
    for name, coord in ds.coords.items():
        print(name)
        print("Shape:", coord.shape)
        print("First values:", coord.values.ravel()[:5])
        print("Last values:", coord.values.ravel()[-5:])

    print("\n===== DATA VARIABLES =====")
    for name, variable in ds.data_vars.items():
        print("Variable:", name)
        print("Shape:", variable.shape)
        print("Dimensions:", variable.dims)
        print("Attributes:", variable.attrs)

    print("\n===== METADATA =====")
    print(ds.attrs)