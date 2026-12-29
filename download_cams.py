from pathlib import Path
import cdsapi

dataset = "cams-europe-air-quality-forecasts"

request = {
    "variable": ["particulate_matter_2.5um"],
    "model": ["ensemble"],
    "level": ["0"],
    "date": ["2024-12-31/2025-01-30"],
    "type": ["forecast"],
    "time": ["00:00"],
    "leadtime_hour": [str(hour) for hour in range(24, 48)],
    "data_format": "netcdf_zip",
    "area": [53, 5, 50, 10]
}

output = (
    Path(__file__).resolve().parent
    / "data"
    / "raw"
    / "cams_pm25_january_2025.zip"
)

output.parent.mkdir(parents=True, exist_ok=True)

client = cdsapi.Client()

print("Requesting CAMS data...")

client.retrieve(dataset, request, str(output))

print("Download completed!")
print(f"File saved at: {output}")