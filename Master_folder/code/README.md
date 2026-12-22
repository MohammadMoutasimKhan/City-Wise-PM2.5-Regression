# City-wise PM2.5 Drivers & Pollution Hotspots (AI-211 Project)

Simple, viva-ready codebase for collecting OpenAQ PM2.5, Google Earth Engine (Sentinel-5P & ESA WorldCover), and Open-Meteo ERA5 weather data, fitting **OLS Linear Regression** and **Gaussian Log-Link GLM** models on a **chronological 80/20 split**, and comparing all four cities (**Lahore, Peshawar, Karachi, and Islamabad**).

## Installation
```bash
pip install -r requirements.txt
```
*(Requires Google Earth Engine authentication via `earthengine authenticate` for satellite/LULC extraction.)*

## Scripts

| Script | Purpose |
| :--- | :--- |
| `get_all_pakistan_sensors_with_city.py` | Fetches all Pakistan OpenAQ locations (`iso=PK`) and labels each sensor with its city (`pakistan_sensors_with_cities.csv`). |
| `fetch_single_sensor_pm25.py` | Downloads daily PST PM2.5 data from OpenAQ v3 for one sensor location ID. |
| `fetch_features_by_latlon.py` | Given a single `(lat, lon)`, fetches ERA5 weather, Sentinel-5P gases, and ESA WorldCover LULC buffers, plus `Corrected_PM25`. |
| `clean_single_station.py` | Given a station name, keeps only complete non-missing rows with valid positive `Raw_PM25 > 0`. |
| `run_glm_loglink_per_city.py` | Fits the 12-variable Gaussian Log-Link GLM (80/20 split) per city -> `../results/Log Link Regression/<City>/`. |
| `run_linear_regression_per_city.py` | Fits the 12-variable OLS Linear Regression (80/20 split) per city -> `../results/Linear Regression/<City>/`. |
| `generate_comparison_results.py` | Generates simplified side-by-side comparison tables (R², RMSE, MAE, Breusch-Pagan, VIF, Durbin-Watson, sign flips) -> `../results/Comparison/`. |
| `predict_city_hotspots.py` | Summarizes station-level PM2.5 hotspots and supports grid prediction. |
| `generate_plots.py` | Generates presentation plots in `../results/Plots/`. |

## Quick Run
```bash
python clean_single_station.py "Abasyn University"
python run_glm_loglink_per_city.py
python run_linear_regression_per_city.py
python generate_comparison_results.py
```
