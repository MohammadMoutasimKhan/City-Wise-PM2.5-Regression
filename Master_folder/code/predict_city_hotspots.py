"""
Hotspot Mapping & Grid Prediction (Proposal Goal G1):
1. Summarizes station-level mean/median/max PM2.5 for every sensor in each city
   (saved to Master_folder/results/Hotspots/<City>_station_hotspots.csv).
2. Optionally predicts PM2.5 across a regular lat/lon grid over a target city
   on a chosen date using the fitted city model (Linear OLS or Log-Link GLM),
   fetching grid-cell ERA5 weather, Sentinel-5P gases, and ESA WorldCover LULC.

Usage:
  # Station-level hotspot summary for all 4 cities (offline, instant):
  python predict_city_hotspots.py --station-means-only

  # Full grid prediction for Lahore on 2026-03-03 using Log-Link GLM:
  python predict_city_hotspots.py --city Lahore --date 2026-03-03 --model loglink --step-deg 0.04
"""

import argparse
import glob
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_DIR = os.path.dirname(CODE_DIR)
HOTSPOT_DIR = os.path.join(MASTER_DIR, "results", "Hotspots")
os.makedirs(HOTSPOT_DIR, exist_ok=True)

CITIES = ["Lahore", "Peshawar", "Karachi", "Islamabad"]
TARGET = "Raw_PM25"

MASTER_VARS = [
    "PCA_CO_NO2", "S5P_CH4", "Built_Up_850m", "Cropland_5000m",
    "Bare_Soil_5000m", "S5P_AAI", "Temp_C", "Shrubland_1000m",
    "Trees_50m", "PBLH_max_m", "RH_mean_pct", "Wind_Speed_ms",
]

CITY_BOXES = {
    "Lahore":    (31.35, 31.62, 74.15, 74.50),
    "Peshawar":  (33.94, 34.07, 71.33, 71.60),
    "Karachi":   (24.78, 25.00, 66.90, 67.28),
    "Islamabad": (33.63, 33.74, 72.97, 73.15),
}


def load_city_df(city: str) -> pd.DataFrame:
    city_dir = os.path.join(MASTER_DIR, city)
    csv_files = sorted(glob.glob(os.path.join(city_dir, "*.csv")))
    dfs = []
    for f in csv_files:
        d = pd.read_csv(f)
        d.columns = d.columns.str.strip()
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for col in MASTER_VARS + ["S5P_CO", "S5P_NO2"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=[TARGET] + MASTER_VARS).copy()


def export_station_hotspots(city: str) -> str:
    df = load_city_df(city)
    agg = (
        df.groupby(["Location", "Latitude", "Longitude"], as_index=False)
        .agg(
            N_Days=(TARGET, "count"),
            Mean_Raw_PM25=(TARGET, "mean"),
            Median_Raw_PM25=(TARGET, "median"),
            Max_Raw_PM25=(TARGET, "max"),
            Mean_Corrected_PM25=("Corrected_PM25", "mean"),
            Built_Up_850m=("Built_Up_850m", "first"),
            Trees_50m=("Trees_50m", "first"),
        )
        .sort_values("Mean_Raw_PM25", ascending=False)
    )
    for c in ["Mean_Raw_PM25", "Median_Raw_PM25", "Max_Raw_PM25", "Mean_Corrected_PM25", "Built_Up_850m", "Trees_50m"]:
        agg[c] = agg[c].round(2)

    out_path = os.path.join(HOTSPOT_DIR, f"{city}_station_hotspots.csv")
    agg.to_csv(out_path, index=False)
    print(f"[Station Hotspots] {city:<10} | {len(agg):<2} stations | Top hotspot: {agg.iloc[0]['Location']} ({agg.iloc[0]['Mean_Raw_PM25']} ug/m3) -> {out_path}")
    return out_path


def run_grid_prediction(city: str, target_date: str, model_type: str, step_deg: float) -> None:
    # Reuse helpers from fetch_features_by_latlon.py in the same folder
    from fetch_features_by_latlon import init_gee, fetch_era5_weather, fetch_s5p_gases, fetch_lulc

    df = load_city_df(city)
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date_dt", "Location"]).reset_index(drop=True)

    # Fit model & scaling strictly on the 80% chronological training split
    unique_dates = np.sort(df["date_dt"].unique())
    cutoff_date = unique_dates[int(len(unique_dates) * 0.8)]
    train_df = df[df["date_dt"] < cutoff_date].copy()

    means = {v: train_df[v].mean() for v in MASTER_VARS}
    stds = {v: train_df[v].std() for v in MASTER_VARS}
    for v in MASTER_VARS:
        train_df[f"Z_{v}"] = (train_df[v] - means[v]) / stds[v]

    f_str = f"{TARGET} ~ {' + '.join(['Z_' + v for v in MASTER_VARS])}"
    if model_type == "loglink":
        model = smf.glm(f_str, data=train_df, family=sm.families.Gaussian(link=sm.families.links.Log())).fit()
    else:
        model = smf.ols(f_str, data=train_df).fit()

    # PCA parameters from training S5P_CO and S5P_NO2
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    co_no2_scaler = StandardScaler().fit(train_df[["S5P_CO", "S5P_NO2"]])
    co_no2_pca = PCA(n_components=1).fit(co_no2_scaler.transform(train_df[["S5P_CO", "S5P_NO2"]]))
    pca_sign = -1.0 if co_no2_pca.components_[0].sum() < 0 else 1.0

    # Build regular lat/lon grid
    lat_min, lat_max, lon_min, lon_max = CITY_BOXES[city]
    lats = np.arange(lat_min, lat_max + 1e-6, step_deg)
    lons = np.arange(lon_min, lon_max + 1e-6, step_deg)
    grid_pts = [(round(float(la), 4), round(float(lo), 4)) for la in lats for lo in lons]
    print(f"\nGenerating {len(grid_pts)} grid points for {city} on {target_date} ({model_type})...")

    init_gee()
    grid_rows = []
    for idx, (la, lo) in enumerate(grid_pts, 1):
        w = fetch_era5_weather(la, lo, target_date, target_date)
        s5p = fetch_s5p_gases(la, lo, target_date, target_date)
        lulc = fetch_lulc(la, lo)

        row = {"date": target_date, "Latitude": la, "Longitude": lo}
        if not w.empty:
            row.update(w.iloc[0].to_dict())
        if not s5p.empty:
            row.update(s5p.iloc[0].to_dict())
        row.update(lulc)

        co_val, no2_val = row.get("S5P_CO"), row.get("S5P_NO2")
        if pd.notna(co_val) and pd.notna(no2_val):
            row["PCA_CO_NO2"] = float(pca_sign * co_no2_pca.transform(co_no2_scaler.transform([[co_val, no2_val]]))[0, 0])
        else:
            row["PCA_CO_NO2"] = np.nan

        grid_rows.append(row)
        if idx % 10 == 0 or idx == len(grid_pts):
            print(f"  Grid progress: {idx}/{len(grid_pts)}")

    gdf = pd.DataFrame(grid_rows)
    valid_mask = gdf[MASTER_VARS].notna().all(axis=1)
    for v in MASTER_VARS:
        gdf[f"Z_{v}"] = (gdf[v] - means[v]) / stds[v]

    gdf["Predicted_Raw_PM25"] = np.nan
    if valid_mask.any():
        gdf.loc[valid_mask, "Predicted_Raw_PM25"] = model.predict(gdf.loc[valid_mask]).values
        gdf.loc[valid_mask, "Predicted_Corrected_PM25"] = 0.534 * gdf.loc[valid_mask, "Predicted_Raw_PM25"] + 1.384

    gdf = gdf.sort_values("Predicted_Raw_PM25", ascending=False)
    out_csv = os.path.join(HOTSPOT_DIR, f"{city}_grid_predictions_{target_date}_{model_type}.csv")
    gdf.to_csv(out_csv, index=False)
    print(f"Saved grid predictions ({valid_mask.sum()}/{len(gdf)} valid cells) -> {out_csv}")


def main():
    parser = argparse.ArgumentParser(description="City PM2.5 hotspot summary and grid prediction.")
    parser.add_argument("--city", choices=CITIES, help="City for grid prediction (or all if --station-means-only)")
    parser.add_argument("--date", default="2026-03-03", help="Date PST (YYYY-MM-DD) for grid prediction")
    parser.add_argument("--model", choices=["loglink", "linear"], default="loglink", help="Model for grid prediction")
    parser.add_argument("--step-deg", type=float, default=0.04, help="Grid spacing in degrees (~4.4 km)")
    parser.add_argument("--station-means-only", action="store_true", help="Only compute station-level hotspot CSVs")
    args = parser.parse_args()

    target_cities = [args.city] if args.city else CITIES
    for c in target_cities:
        export_station_hotspots(c)

    if not args.station_means_only:
        if not args.city:
            raise SystemExit("Please specify --city when running full grid prediction (or pass --station-means-only).")
        run_grid_prediction(args.city, args.date, args.model, args.step_deg)


if __name__ == "__main__":
    main()
