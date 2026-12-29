# AeroBayes — Stage 1: acquiring ground observations

Proposed paper: *When Does Multi-Fidelity Learning Help? An Uncertainty-Aware Investigation of Measurement Quality and Quantity in PM2.5 Reconstruction.*

## Scope
- Pilot: North Rhine-Westphalia (NRW), Germany; background-monitoring stations.
- Observation period: January 1–31, 2025 (UTC).
- Pollutant: PM2.5 (µg/m³).
- Source: German Environment Agency (UBA) Air Data API, official national ground monitoring data. This is a practical alternative to acquiring the same type of measurements through the EEA; EEA equivalence/verification is not assumed.
- API documentation: https://www.umweltbundesamt.de/system/files/medien/358/dokumente/schnittstellenbeschreibung_luftdaten_api_v4.pdf
- Portal: https://luftdaten.umweltbundesamt.de/en
- Station inventory: API /stations/json; scope ID 2 denotes hourly averages and component ID 9 denotes PM2.5.

## Files
- `download_uba.py`: Python 3.10+ downloader and audit, standard library only.
- `data/raw/`: raw JSON responses, including the station inventory. Keep for provenance.
- `data/processed/hourly_pm25.csv`: numeric, finite, nonnegative hourly readings, timestamps converted from UBA's fixed CET to UTC.
- `data/processed/daily_pm25.csv`: UTC daily means with >=18 screened valid numeric hourly records (75% coverage heuristic).
- `data/processed/station_metadata.csv`: coordinates and classifications for stations with retained readings.
- `data/processed/station_audit.csv`: record counts for each candidate; zero readings do not necessarily mean no PM2.5 monitoring. A fetch error is separately recorded.
- `data/processed/summary.json`: counts and acquisition summary.

## Reproduce
Run `python download_uba.py`. Existing raw JSON files are reused to support traceability. For a fresh download, archive or remove the raw files before rerunning. Requests retrieve January 1 through February 1 in CET, to cover all January days in UTC. No missing values are imputed.

## Scientific limitations
The API response is not a substitute for independently verified station-level quality-control metadata. Screening in this pilot is limited to numeric, finite, nonnegative PM2.5 observations. The 18-hour threshold is a research assumption, not a claim of regulatory validity. Station metadata are filtered for the pilot and require further review. Do not use this dataset for regulatory compliance or health advisories. No models were trained, no novelty or performance is claimed.

## Next: lower-fidelity information
Use CAMS European Air Quality Forecasts (not analysis/reanalysis for the primary experiment).
https://ads.atmosphere.copernicus.eu/datasets/cams-europe-air-quality-forecasts?tab=download

Choose surface PM2.5, ensemble, forecast, 00 UTC initialization, NetCDF, bounding rectangle N=53 W=5 S=50 E=10 (order N,W,S,E if prompted). Start with initialization dates 2024-12-31 through 2025-01-30 and leads 24–47 h to forecast daily January 2025 UTC observations. Actual download parameters are subject to the current portal. ADS login and data licence acceptance are required; CAMS files are NOT included. Retain issue/initialization time and valid time, data units and original files. Prior-day forecast data reduce direct same-period assimilation leakage; check station assimilation history and independence before final claims.

After matching CAMS forecasts to station locations and UTC dates, reserve independent spatial test stations (prefer grouped spatial blocks); use training-only normalization/hyperparameter fitting; keep test observations unperturbed. Evaluate training-only noise and scarcity scenarios with repeated seeds.
