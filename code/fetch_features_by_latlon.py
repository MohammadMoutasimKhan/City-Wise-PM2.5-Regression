"""
Fetch all satellite (Sentinel-5P), land-use (ESA WorldCover LULC), and weather (ERA5)
variables for a SINGLE (latitude, longitude) coordinate, and include the
Corrected_PM25 column (computed if --pm25-csv is provided, or left as a ready column).

Usage:
    python fetch_features_by_latlon.py 34.03218 71.58641
    python fetch_features_by_latlon.py --lat 34.03218 --lon 71.58641 --start 2025-06-01 --end 2026-11-30
    python fetch_features_by_latlon.py --lat 34.03218 --lon 71.58641 --pm25-csv ../Peshawar/Abasyn_University_4600078.csv
"""

import argparse
import os
from datetime import datetime, timedelta
import ee
import numpy as np
import pandas as pd
import requests
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ── 1. Earth Engine Initialization ─────────────────────────────────────────
GEE_PROJECT = os.environ.get("GEE_PROJECT", "decisive-studio-491120-p5")

MASTER_COLUMNS = [
    "date", "Location", "Latitude", "Longitude",
    "Corrected_PM25", "Raw_PM25",
    "S5P_CH4", "S5P_NO2", "PCA_CO_NO2", "S5P_CO", "S5P_SO2", "S5P_HCHO", "S5P_AAI",
    "Built_Up_850m", "Trees_50m", "Cropland_5000m", "Bare_Soil_5000m", "Shrubland_1000m",
    "Temp_C", "Wind_Speed_ms", "Precipitation_mm", "PBLH_max_m", "RH_mean_pct",
]

S5P_DATASETS = {
    "S5P_CH4":  ("COPERNICUS/S5P/OFFL/L3_CH4",    "CH4_column_volume_mixing_ratio_dry_air"),
    "S5P_NO2":  ("COPERNICUS/S5P/OFFL/L3_NO2",    "tropospheric_NO2_column_number_density"),
    "S5P_CO":   ("COPERNICUS/S5P/OFFL/L3_CO",     "CO_column_number_density"),
    "S5P_SO2":  ("COPERNICUS/S5P/OFFL/L3_SO2",    "SO2_column_number_density"),
    "S5P_HCHO": ("COPERNICUS/S5P/OFFL/L3_HCHO",   "tropospheric_HCHO_column_number_density"),
    "S5P_AAI":  ("COPERNICUS/S5P/OFFL/L3_AER_AI", "absorbing_aerosol_index"),
}

LULC_BUFFERS = {
    "Built_Up_850m":   (850,  50),  # Built-up
    "Trees_50m":       (50,   10),  # Tree cover
    "Cropland_5000m":  (5000, 40),  # Cropland
    "Bare_Soil_5000m": (5000, 60),  # Bare / sparse vegetation
    "Shrubland_1000m": (1000, 20),  # Shrubland
}


def init_gee():
    try:
        ee.Initialize(project=GEE_PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=GEE_PROJECT)


def fetch_era5_weather(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Fetch daily ERA5 weather in PST (Asia/Karachi) from Open-Meteo Archive."""
    url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start}&end_date={end}"
        f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,boundary_layer_height"
        f"&daily=precipitation_sum&wind_speed_unit=ms&timezone=Asia%2FKarachi"
    )
    res = requests.get(url, timeout=60)
    res.raise_for_status()
    data = res.json()

    hourly_df = pd.DataFrame({
        "time": pd.to_datetime(data["hourly"]["time"]),
        "Temp_C": data["hourly"]["temperature_2m"],
        "RH_mean_pct": data["hourly"]["relative_humidity_2m"],
        "Wind_Speed_ms": data["hourly"]["wind_speed_10m"],
        "PBLH_max_m": data["hourly"]["boundary_layer_height"],
    })
    hourly_df["date"] = hourly_df["time"].dt.strftime("%Y-%m-%d")

    daily_weather = hourly_df.groupby("date", as_index=False).agg({
        "Temp_C": "mean",
        "RH_mean_pct": "mean",
        "Wind_Speed_ms": "mean",
        "PBLH_max_m": "max",
    })

    precip_df = pd.DataFrame({
        "date": pd.to_datetime(data["daily"]["time"]).strftime("%Y-%m-%d"),
        "Precipitation_mm": data["daily"]["precipitation_sum"],
    })
    return pd.merge(daily_weather, precip_df, on="date", how="left")


def fetch_s5p_gases(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Fetch daily Sentinel-5P gas columns in PST without interpolation."""
    point = ee.Geometry.Point([lon, lat])
    ee_start = (datetime.strptime(start, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
    ee_end_excl = (datetime.strptime(end, "%Y-%m-%d") + timedelta(days=2)).strftime("%Y-%m-%d")

    s5p_df = pd.DataFrame({"date": pd.date_range(start=start, end=end).strftime("%Y-%m-%d")})

    for col_name, (col_id, band) in S5P_DATASETS.items():
        col = ee.ImageCollection(col_id).select(band).filterBounds(point).filterDate(ee_start, ee_end_excl)
        reg = col.getRegion(point, 1113).getInfo()
        if len(reg) > 1:
            tdf = pd.DataFrame(reg[1:], columns=reg[0])
            tdf["date"] = (pd.to_datetime(tdf["time"], unit="ms") + pd.Timedelta(hours=5)).dt.strftime("%Y-%m-%d")
            tdf[band] = pd.to_numeric(tdf[band], errors="coerce")
            daily = (
                tdf[(tdf["date"] >= start) & (tdf["date"] <= end)]
                .groupby("date", as_index=False)[band]
                .mean()
                .rename(columns={band: col_name})
            )
            s5p_df = pd.merge(s5p_df, daily, on="date", how="left")
        else:
            s5p_df[col_name] = np.nan

    return s5p_df


def fetch_lulc(lat: float, lon: float) -> dict[str, float]:
    """Fetch ESA WorldCover v200 land-cover percentages around (lat, lon)."""
    point = ee.Geometry.Point([lon, lat])
    lulc_img = ee.ImageCollection("ESA/WorldCover/v200").first()

    ee_dict = {
        name: lulc_img.reduceRegion(
            reducer=ee.Reducer.frequencyHistogram(),
            geometry=point.buffer(radius),
            scale=10,
            maxPixels=1e9,
        ).get("Map")
        for name, (radius, _) in LULC_BUFFERS.items()
    }
    res = ee.Dictionary(ee_dict).getInfo()

    out = {}
    for name, (_, class_val) in LULC_BUFFERS.items():
        hist = res.get(name) or {}
        total = sum(hist.values())
        out[name] = (hist.get(str(class_val), 0) / total * 100.0) if total > 0 else 0.0
    return out


def compute_pca_co_no2(df: pd.DataFrame) -> pd.Series:
    """Compute PCA_CO_NO2 on rows where both S5P_CO and S5P_NO2 are available."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    valid_mask = df["S5P_CO"].notna() & df["S5P_NO2"].notna()
    if valid_mask.sum() >= 2:
        scaled = StandardScaler().fit_transform(df.loc[valid_mask, ["S5P_CO", "S5P_NO2"]])
        pca = PCA(n_components=1)
        vals = pca.fit_transform(scaled).ravel()
        if pca.components_[0].sum() < 0:
            vals = -vals
        out.loc[valid_mask] = vals
    return out


def main():
    parser = argparse.ArgumentParser(description="Fetch ERA5, S5P, and LULC features for one lat/lon.")
    parser.add_argument("pos_lat", nargs="?", type=float, help="Latitude")
    parser.add_argument("pos_lon", nargs="?", type=float, help="Longitude")
    parser.add_argument("--lat", type=float, help="Latitude")
    parser.add_argument("--lon", type=float, help="Longitude")
    parser.add_argument("--location", default="", help="Optional location label")
    parser.add_argument("--start", default="2025-06-01", help="Start date PST (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-11-30", help="End date PST (YYYY-MM-DD)")
    parser.add_argument("--pm25-csv", default="", help="Optional raw PM2.5 CSV to merge & compute Corrected_PM25")
    parser.add_argument(
        "--output-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="Folder to save the output CSV (defaults to script folder)",
    )
    args = parser.parse_args()

    lat = args.lat if args.lat is not None else args.pos_lat
    lon = args.lon if args.lon is not None else args.pos_lon
    if lat is None:
        lat = float(input("Enter Latitude (e.g. 34.03218): ").strip())
    if lon is None:
        lon = float(input("Enter Longitude (e.g. 71.58641): ").strip())

    loc_label = args.location.strip() or f"Point_{lat:.4f}_{lon:.4f}"

    print(f"Initializing Google Earth Engine for {loc_label} ({lat}, {lon})...")
    init_gee()

    print("1/3 Fetching ERA5 weather (Open-Meteo)...")
    weather_df = fetch_era5_weather(lat, lon, args.start, args.end)

    print("2/3 Fetching Sentinel-5P satellite gases (GEE)...")
    s5p_df = fetch_s5p_gases(lat, lon, args.start, args.end)

    print("3/3 Fetching ESA WorldCover LULC buffers (GEE)...")
    lulc_vals = fetch_lulc(lat, lon)

    df = pd.merge(s5p_df, weather_df, on="date", how="left")
    df["Location"] = loc_label
    df["Latitude"] = lat
    df["Longitude"] = lon
    for col, val in lulc_vals.items():
        df[col] = val

    df["PCA_CO_NO2"] = compute_pca_co_no2(df)

    # Add Raw_PM25 and Corrected_PM25 = 0.534 * Raw_PM25 + 1.384
    if args.pm25_csv:
        pm_raw = pd.read_csv(args.pm25_csv)
        pm_raw.columns = pm_raw.columns.str.strip()
        pm_raw = pm_raw[["date_PST", "pm25_avg_ugm3"]].rename(
            columns={"date_PST": "date", "pm25_avg_ugm3": "Raw_PM25"}
        )
        pm_raw["Raw_PM25"] = pd.to_numeric(pm_raw["Raw_PM25"], errors="coerce")
        df = pd.merge(df, pm_raw, on="date", how="left")
        df["Corrected_PM25"] = 0.534 * df["Raw_PM25"] + 1.384
    else:
        df["Raw_PM25"] = np.nan
        df["Corrected_PM25"] = np.nan

    df = df[MASTER_COLUMNS].sort_values("date")

    os.makedirs(args.output_dir, exist_ok=True)
    safe_loc = loc_label.replace(" ", "_").replace("/", "_").replace("\\", "_")
    out_path = os.path.join(args.output_dir, f"{safe_loc}_features.csv")
    df.to_csv(out_path, index=False)

    print(f"\nSaved {len(df)} days ({args.start} .. {args.end}) -> {out_path}")


if __name__ == "__main__":
    main()
