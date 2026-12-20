"""
Fetch daily PM2.5 data (PST) from OpenAQ v3 for a single sensor location ID
and save a CSV matching the exact schema of Abasyn_University_4600078.csv.

Usage:
    python fetch_single_sensor_pm25.py 4600078
    python fetch_single_sensor_pm25.py --sensor-id 4600078 --start 2025-06-01 --end 2026-11-30
    python fetch_single_sensor_pm25.py   (interactive prompt)
"""

import argparse
import csv
import os
import re
import time
from datetime import datetime, timedelta
import requests

API_KEY = os.environ.get(
    "OPENAQ_API_KEY",
    "b2ab33449ed1b79a524b695c09ecb32f37680aa238d31cc0d26fe3cedb6376fa",
)
HDR = {"X-API-Key": API_KEY}
API_BASE = "https://api.openaq.org/v3"

CSV_COLUMNS = [
    "date_PST",
    "datetime_from_PST",
    "datetime_from_UTC",
    "pm25_avg_ugm3",
    "pm25_min",
    "pm25_max",
    "pm25_median",
    "pm25_sd",
    "coverage_pct",
    "obs_count",
    "expected_count",
    "has_flags",
    "location_id",
    "pm25_sensor_id",
    "station_name",
]


def safe_filename(name: str, loc_id: str) -> str:
    """Convert station name and location ID to a safe, unique filename."""
    clean = re.sub(r'[\\/:*?"<>|]', "_", name.strip())
    clean = re.sub(r"\s+", "_", clean)
    clean = re.sub(r"_+", "_", clean).strip("_")
    return f"{clean[:80] or 'Sensor'}_{loc_id}.csv"


def api_get(url: str, params: dict | None = None) -> dict:
    """GET request with retry/backoff for transient errors or 429 rate limits."""
    for attempt in range(5):
        r = requests.get(url, headers=HDR, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Failed after 5 attempts: {url}")


def get_location_and_pm25_sensor(location_id: str) -> tuple[str, str]:
    """Fetch station name and its PM2.5 sensor ID from OpenAQ v3."""
    loc_data = api_get(f"{API_BASE}/locations/{location_id}")
    results = loc_data.get("results", [])
    if not results:
        raise ValueError(f"No location found on OpenAQ for ID: {location_id}")

    station_name = (results[0].get("name") or f"Sensor_{location_id}").strip()

    sensors_data = api_get(f"{API_BASE}/locations/{location_id}/sensors")
    pm25_sensor_id = None
    for s in sensors_data.get("results", []):
        param_name = ((s.get("parameter") or {}).get("name") or "").lower()
        if param_name in ("pm25", "pm2.5"):
            pm25_sensor_id = str(s["id"])
            break

    if not pm25_sensor_id:
        raise ValueError(f"Location {location_id} ({station_name}) has no PM2.5 sensor.")

    return station_name, pm25_sensor_id


def fetch_daily_pm25(pm25_sensor_id: str, date_from: str, date_to: str) -> list[dict]:
    """Fetch daily PM2.5 records covering [date_from, date_to] in PST."""
    # Pad API query by +-1/2 days so UTC->PST boundary days are not clipped
    api_from = (datetime.strptime(date_from, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
    api_to = (datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=2)).strftime("%Y-%m-%d")

    records = []
    page = 1
    while True:
        data = api_get(
            f"{API_BASE}/sensors/{pm25_sensor_id}/days",
            params={
                "date_from": api_from,
                "date_to": api_to,
                "limit": 1000,
                "page": page,
            },
        )
        page_data = data.get("results", [])
        if not page_data:
            break

        records.extend(page_data)
        found = (data.get("meta") or {}).get("found", 0)
        try:
            found_int = int(found)
        except (ValueError, TypeError):
            found_int = 999999

        if len(records) >= found_int or len(page_data) < 1000:
            break

        page += 1
        time.sleep(0.25)

    return records


def build_rows(
    records: list[dict],
    location_id: str,
    pm25_sensor_id: str,
    station_name: str,
    date_from: str,
    date_to: str,
) -> list[dict]:
    """Transform OpenAQ daily records into the 15-column PST CSV schema."""
    by_date = {}
    for rec in records:
        period = rec.get("period") or {}
        dt_local = (period.get("datetimeFrom") or {}).get("local", "")
        dt_utc = (period.get("datetimeFrom") or {}).get("utc", "")
        d_pst = dt_local[:10] if dt_local else ""
        if not (date_from <= d_pst <= date_to):
            continue

        summary = rec.get("summary") or {}
        coverage = rec.get("coverage") or {}
        flag = (rec.get("flagInfo") or {}).get("hasFlags", False)

        by_date[d_pst] = {
            "date_PST": d_pst,
            "datetime_from_PST": dt_local,
            "datetime_from_UTC": dt_utc,
            "pm25_avg_ugm3": rec.get("value", ""),
            "pm25_min": summary.get("min", ""),
            "pm25_max": summary.get("max", ""),
            "pm25_median": summary.get("median", ""),
            "pm25_sd": summary.get("sd", ""),
            "coverage_pct": coverage.get("percentComplete", ""),
            "obs_count": coverage.get("observedCount", ""),
            "expected_count": coverage.get("expectedCount", ""),
            "has_flags": flag,
            "location_id": location_id,
            "pm25_sensor_id": pm25_sensor_id,
            "station_name": station_name,
        }

    return [by_date[d] for d in sorted(by_date.keys())]


def main():
    parser = argparse.ArgumentParser(description="Download daily PM2.5 CSV for one OpenAQ sensor ID.")
    parser.add_argument("pos_sensor_id", nargs="?", help="OpenAQ location/sensor ID (e.g. 4600078)")
    parser.add_argument("--sensor-id", dest="opt_sensor_id", help="OpenAQ location/sensor ID")
    parser.add_argument("--start", default="2025-01-01", help="Start date PST (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-11-30", help="End date PST (YYYY-MM-DD)")
    parser.add_argument(
        "--output-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="Folder to save the output CSV (defaults to script folder)",
    )
    args = parser.parse_args()

    sensor_id = (args.opt_sensor_id or args.pos_sensor_id or "").strip()
    if not sensor_id:
        sensor_id = input("Enter OpenAQ sensor/location ID (e.g. 4600078): ").strip()
    if not sensor_id.isdigit():
        raise SystemExit(f"Invalid sensor ID: {sensor_id!r}")

    print(f"Looking up location {sensor_id}...")
    station_name, pm25_sid = get_location_and_pm25_sensor(sensor_id)
    print(f"Station: {station_name} | PM2.5 sensor ID: {pm25_sid}")

    print(f"Fetching daily PM2.5 ({args.start} to {args.end} PST)...")
    records = fetch_daily_pm25(pm25_sid, args.start, args.end)
    rows = build_rows(records, sensor_id, pm25_sid, station_name, args.start, args.end)

    if not rows:
        print("No daily PM2.5 records found in the specified date range.")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, safe_filename(station_name, sensor_id))
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} days ({rows[0]['date_PST']} .. {rows[-1]['date_PST']}) -> {out_path}")


if __name__ == "__main__":
    main()
