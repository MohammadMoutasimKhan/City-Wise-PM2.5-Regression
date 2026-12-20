# City-wise PM2.5 Drivers & Pollution Hotspots (AI-211 Course Project)

**Course:** AI-211 Artificial Intelligence and Machine Learning, GIK Institute (Fall 2026) · **Track:** Machine Learning (Prediction)

**Authors:** Mohammad Moutasim Khan (2025417), Eihaab Ahmed Rashid (2025197), Abdul Kabeer Awan DOAT (2025015)

Repository: https://github.com/MohammadMoutasimKhan/City-Wise-PM2.5-Regression

## Overview
For **Lahore, Peshawar, Karachi and Islamabad**, this project links daily ground PM2.5 (OpenAQ) to Sentinel-5P satellite columns, ESA WorldCover land-cover fractions and ERA5 weather (via Open-Meteo). One **OLS linear regression** and one **Gaussian log-link GLM** are fitted per city on 12 z-scored predictors with a **chronological 80/20 train/test split**, compared against a train-mean baseline, and used to study drivers (G2), compare cities (G3) and rank station hotspots (G1).

Dataset: 116 stations, 7,915 complete station-days, June 2025 – November 2026 (Lahore 4,982 · Karachi 1,487 · Peshawar 1,111 · Islamabad 335).

### Headline test results (final 20% of dates)
| City | Best model | Test R² | Test RMSE | Baseline RMSE |
| :--- | :--- | :---: | :---: | :---: |
| Lahore | OLS | 43.81% | 53.84 | 73.42 |
| Peshawar | Log-link GLM | 27.62% | 44.64 | 52.60 |
| Karachi | OLS | 61.15% | 16.18 | 26.41 |
| Islamabad | Log-link GLM | 59.22% | 18.45 | 30.51 |

## Repository layout
```
code/                  Python scripts (see run order below)
Master_folder/
  Lahore/ Peshawar/ Karachi/ Islamabad/   per-station feature CSVs (model input)
  results/
    Linear Regression/<City>/             OLS result tables
    Log Link Regression/<City>/           GLM result tables
    Comparison/                           10 side-by-side tables + 11_COMPARISON_SUMMARY.md
    Hotspots/                             station-level hotspot tables
    Plots/                                per-city and combined figures
report.pdf             Final IEEE-format report
requirements.txt
```

## Installation
```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```
Google Earth Engine access is needed only for re-extracting satellite/land-cover features: run `earthengine authenticate` once. Do not commit credentials.

## Data sources and preparation
| Data | Source |
| :--- | :--- |
| Daily PM2.5 | OpenAQ v3 (https://openaq.org), Pakistan stations, PST daily means |
| Pollutant columns (CH4, NO2, CO, SO2, HCHO, AAI) | Sentinel-5P TROPOMI via Google Earth Engine (1,113 m) |
| Land cover (built-up, trees, cropland, bare soil, shrubland) | ESA WorldCover v200 via Google Earth Engine (10 m, station buffers) |
| Weather (temperature, humidity, wind, boundary-layer height, precipitation) | ERA5 via Open-Meteo archive API |

The prepared per-station CSVs used in the report are already in `Master_folder/<City>/`, so **the models and plots can be reproduced without any API access** (start at step 4 below). To rebuild the data from scratch, run steps 1–3.

## Scripts and run order
Run from inside `code/`.

| Step | Script | Purpose |
| :--- | :--- | :--- |
| 1 | `get_all_pakistan_sensors_with_city.py` | List all Pakistan OpenAQ locations and label each with its city (`pakistan_sensors_with_cities.csv`). |
| 2 | `fetch_single_sensor_pm25.py --sensor-id <ID>` | Download daily PST PM2.5 for one OpenAQ location. |
| 3 | `fetch_features_by_latlon.py` | For a `(lat, lon)`, attach ERA5, Sentinel-5P and WorldCover features, the CO/NO2 principal component and `Corrected_PM25`. |
| 4 | `run_linear_regression_per_city.py` | Fit per-city OLS → `results/Linear Regression/<City>/`. |
| 4 | `run_glm_loglink_per_city.py` | Fit per-city Gaussian log-link GLM → `results/Log Link Regression/<City>/`. |
| 5 | `generate_comparison_results.py` | Build the 10 comparison/diagnostic tables in `results/Comparison/`. |
| 6 | `predict_city_hotspots.py --station-means-only` | Station-level hotspot tables (add `--city <City> --date YYYY-MM-DD` for grid prediction). |
| 7 | `generate_plots.py` | Draw per-city and combined figures in `results/Plots/`. |

Quick start (no API needed):
```bash
cd code
python run_linear_regression_per_city.py
python run_glm_loglink_per_city.py
python generate_comparison_results.py
python predict_city_hotspots.py --station-means-only
python generate_plots.py
```

## Method summary
- **Predictors (12, z-scored with training statistics only):** `PCA_CO_NO2`, `S5P_CH4`, `S5P_AAI`, `Built_Up_850m`, `Trees_50m`, `Cropland_5000m`, `Bare_Soil_5000m`, `Shrubland_1000m`, `Temp_C`, `PBLH_max_m`, `RH_mean_pct`, `Wind_Speed_ms`.
- **Target:** `Raw_PM25` (µg/m³). `Corrected_PM25 = 0.534 * Raw_PM25 + 1.384` is stored for reference.
- **Split:** earliest 80% of unique dates train, latest 20% test (no future information in training).
- **Metrics:** RMSE, MAE, R² vs. train-mean baseline; VIF, Breusch–Pagan, Durbin–Watson, seasonal and regime errors.

## Notes and limitations
Test sets cover roughly Aug–Nov 2026 only, Islamabad has just 335 rows, and land-cover predictors are collinear in Peshawar and Islamabad. See `report.pdf` for details.

## AI use disclosure
All code in this project was written with the help of AI tools.
