from pathlib import Path
import datetime as dt
import shutil
import zipfile

import cdsapi
import download_uba as uba


# ==========================================
# CREATE SEPARATE VALIDATION DIRECTORIES
# ==========================================

ROOT = Path(__file__).resolve().parent

FEB = ROOT / "validation" / "february_2025"

RAW = FEB / "data" / "raw"
PROCESSED = FEB / "data" / "processed"

FROZEN = FEB / "frozen_january"

for directory in [RAW, PROCESSED, FROZEN]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# FREEZE JANUARY MODEL AND CALIBRATION
# ==========================================

files_to_freeze = [

    ROOT / "results/calibration/calibration_factors.csv",

    ROOT / "data/processed/station_folds.csv",

    ROOT / "gaussian_process.py",

    ROOT / "mean_uncertainty_gp.py",

    ROOT / "robustness_noise_aware.py"
]

for source in files_to_freeze:

    destination = FROZEN / source.name

    if destination.exists():

        if source.read_bytes() != destination.read_bytes():

            raise ValueError(
                f"Frozen file has changed: {source.name}"
            )

    else:

        shutil.copy2(
            source,
            destination
        )

print("\nJanuary model and calibration frozen.")


# ==========================================
# DOWNLOAD FEBRUARY UBA OBSERVATIONS
# ==========================================

print("\n===== DOWNLOADING UBA DATA =====")

# Override the original downloader's
# date range and output directories

uba.RAW = RAW
uba.OUT = PROCESSED

uba.DATE_FROM = "2025-02-01"
uba.DATE_TO = "2025-03-01"

uba.FIRST = dt.date(
    2025, 2, 1
)

uba.LAST = dt.date(
    2025, 2, 28
)

uba.main()


# ==========================================
# DOWNLOAD FEBRUARY CAMS FORECASTS
# ==========================================

print("\n===== DOWNLOADING CAMS DATA =====")

dataset = "cams-europe-air-quality-forecasts"

request = {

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
        "2025-01-31/2025-02-27"
    ],

    "type": [
        "forecast"
    ],

    "time": [
        "00:00"
    ],

    "leadtime_hour": [
        str(hour)
        for hour in range(24, 48)
    ],

    "data_format": "netcdf_zip",

    "area": [
        53, 5, 50, 10
    ]
}

target = RAW / "cams_pm25_february_2025.zip"

if not target.exists():

    client = cdsapi.Client()

    client.retrieve(
        dataset,
        request,
        str(target)
    )

else:

    print("CAMS archive already exists.")


# ==========================================
# INSPECT DOWNLOADED ARCHIVE
# ==========================================

assert zipfile.is_zipfile(target)

with zipfile.ZipFile(target) as archive:

    assert archive.testzip() is None

    print("\nCAMS archive contents:")

    for filename in archive.namelist():
        print(filename)


# ==========================================
# DOWNLOAD COMPLETE
# ==========================================

print("\nFebruary acquisition completed.")

print(
    f"Validation directory: {FEB}"
)

print(
    "January datasets and experimental "
    "results remain unchanged."
)