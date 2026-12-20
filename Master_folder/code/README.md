# City-wise PM2.5 Drivers & Pollution Hotspots (AI-211 Project)

Codebase for collecting OpenAQ PM2.5, Google Earth Engine (Sentinel-5P & ESA WorldCover), and Open-Meteo ERA5 reanalysis data, fitting city-wise **Gaussian Log-Link GLM** and **OLS Linear Regression** models, comparing them side-by-side, and mapping pollution hotspots across **Lahore, Peshawar, Karachi, and Islamabad**.

## Installation
```bash
pip install -r requirements.txt
```
*(Requires Google Earth Engine authentication via `earthengine authenticate` for satellite/LULC extraction.)*

## Scripts & Run Order

| Script | Purpose |
| :--- | :--- |
| `get_all_pakistan_sensors_with_city.py` | Fetches all Pakistan OpenAQ locations (`iso=PK`) and labels each sensor with its city (`pakistan_sensors_with_cities.csv`). |
| `fetch_single_sensor_pm25.py` | Downloads daily PST PM2.5 data from OpenAQ v3 for any given sensor location ID (`--sensor-id <ID>`). |
| `fetch_features_by_latlon.py` | Given a single `(lat, lon)`, fetches ERA5 weather, Sentinel-5P gases, and ESA WorldCover LULC buffers, plus `Corrected_PM25`. |
| `run_glm_loglink_per_city.py` | Fits the 12-variable Gaussian Log-Link GLM per city and writes 3 result tables to `../results/Log Link Regression/<City>/`. |
| `run_linear_regression_per_city.py` | Fits the 12-variable OLS Linear Regression per city and writes 3 result tables to `../results/Linear Regression/<City>/`. |
| `generate_comparison_results.py` | Generates all 10 side-by-side model comparison & diagnostic CSVs in `../results/Comparison/`. |
| `predict_city_hotspots.py` | Summarizes station-level PM2.5 hotspots (`--station-means-only`) and predicts PM2.5 over a regular city grid (`--city <City> --date YYYY-MM-DD`). |

## Quick Examples
```bash
python run_glm_loglink_per_city.py
python run_linear_regression_per_city.py
python generate_comparison_results.py
python predict_city_hotspots.py --station-means-only
```
