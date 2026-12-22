"""
Simple Data Cleaning Script for a Single Station.
Given a station name (full or partial), it finds that station's CSV inside
Master_folder/<City>/, keeps only clean rows with:
  - No missing/NaN values in any column
  - Valid positive PM2.5 (Raw_PM25 > 0)
  (Note: legitimate 0.0 values like Precipitation_mm = 0 on dry days are kept.)

Usage:
  python clean_single_station.py "Abasyn University"
  python clean_single_station.py "Allama Iqbal Town B LHE" --output-dir .
  python clean_single_station.py   (interactive prompt)
"""

import argparse
import glob
import os
import pandas as pd

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_DIR = os.path.dirname(CODE_DIR)
CITIES = ["Lahore", "Peshawar", "Karachi", "Islamabad"]


def find_station_file(station_name: str) -> tuple[str, str]:
    """Search all 4 city folders in Master_folder for a matching station name."""
    query = station_name.strip().lower()
    query_slug = query.replace(" ", "_")

    for city in CITIES:
        city_dir = os.path.join(MASTER_DIR, city)
        if not os.path.isdir(city_dir):
            continue
        for path in sorted(glob.glob(os.path.join(city_dir, "*.csv"))):
            fname = os.path.basename(path).lower()
            if query_slug in fname:
                return city, path
            try:
                head = pd.read_csv(path, nrows=1)
                head.columns = head.columns.str.strip()
                if "Location" in head.columns and query in str(head["Location"].iloc[0]).lower():
                    return city, path
            except Exception:
                continue

    raise FileNotFoundError(f"Could not find a station matching {station_name!r} in Master_folder.")


def clean_station_df(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing values or non-positive Raw_PM25, sort by date."""
    df = df.copy()
    df.columns = df.columns.str.strip()

    # Convert numeric columns safely
    for col in df.columns:
        if col not in ("date", "Location"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows with any missing/NaN value
    df = df.dropna().copy()

    # Remove invalid zero/negative PM2.5 rows
    if "Raw_PM25" in df.columns:
        df = df[df["Raw_PM25"] > 0].copy()

    # Drop duplicate dates and sort chronologically
    if "date" in df.columns:
        df = df.drop_duplicates(subset=["date"]).sort_values("date")

    return df.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Clean a single station CSV by station name.")
    parser.add_argument("station", nargs="?", help='Station name (e.g. "Abasyn University")')
    parser.add_argument(
        "--output-dir",
        default=CODE_DIR,
        help="Folder to save the cleaned CSV (defaults to Master_folder/code)",
    )
    args = parser.parse_args()

    station_name = (args.station or "").strip()
    if not station_name:
        station_name = input('Enter station name (e.g. "Abasyn University"): ').strip()

    city, src_path = find_station_file(station_name)
    raw_df = pd.read_csv(src_path)
    clean_df = clean_station_df(raw_df)

    os.makedirs(args.output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(src_path))[0]
    out_path = os.path.join(args.output_dir, f"{base_name}_cleaned.csv")
    clean_df.to_csv(out_path, index=False)

    print(f"City          : {city}")
    print(f"Source file   : {src_path}")
    print(f"Rows before   : {len(raw_df)}")
    print(f"Rows after    : {len(clean_df)} (dropped {len(raw_df) - len(clean_df)})")
    print(f"Missing values: {int(clean_df.isna().sum().sum())}")
    print(f"Saved cleaned : {out_path}")


if __name__ == "__main__":
    main()
