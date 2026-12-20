"""
Fetch ALL air-quality sensors in Pakistan from the OpenAQ v3 API,
label each sensor with the city it belongs to, and save the result to CSV.

How city assignment works (simple 2-step rule):
1. Target Study Cities (Bounding Boxes):
   Because OpenAQ leaves the `locality` field blank for most Pakistani sensors,
   we check each sensor's (latitude, longitude) against geographic bounding boxes
   for Lahore, Peshawar, Karachi, and Islamabad (plus Rawalpindi).
2. Other Pakistani Cities:
   If a sensor is outside those boxes, we use OpenAQ's `locality` if available,
   check secondary city bounding boxes (e.g. Faisalabad, Multan, Quetta, etc.),
   and otherwise label it "Other (Pakistan)".
"""

import csv
import os
import time
import requests

# ── 1. API & Output Settings ───────────────────────────────────────────────
API_KEY = os.environ.get(
    "OPENAQ_API_KEY",
    "b2ab33449ed1b79a524b695c09ecb32f37680aa238d31cc0d26fe3cedb6376fa",
)
API_URL = "https://api.openaq.org/v3/locations"
HEADERS = {"X-API-Key": API_KEY}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_CSV = os.path.join(SCRIPT_DIR, "pakistan_sensors_with_cities.csv")

# ── 2. Geographic Bounding Boxes: (lat_min, lat_max, lon_min, lon_max) ─────
CITY_BOXES = {
    "Lahore":      (31.25, 31.65, 74.00, 74.60),
    "Peshawar":    (33.85, 34.15, 71.25, 71.75),
    "Karachi":     (24.70, 25.15, 66.80, 67.40),
    "Islamabad":   (33.645, 33.76, 72.95, 73.20),
    "Rawalpindi":  (33.50, 33.645, 72.95, 73.25),
    "Faisalabad":  (31.30, 31.55, 72.95, 73.25),
    "Multan":      (30.05, 30.35, 71.30, 71.65),
    "Gujranwala":  (32.05, 32.30, 74.05, 74.35),
    "Sialkot":     (32.40, 32.60, 74.40, 74.65),
    "Quetta":      (30.10, 30.30, 66.90, 67.15),
    "Hyderabad":   (25.30, 25.50, 68.25, 68.45),
}

# Special edge cases along the Islamabad / Rawalpindi border:
# - Two Rawalpindi sensors sit slightly north of 33.645
# - Two Islamabad sensors (Zone 5 Mughal Village & Fair Finance) sit slightly outside the main box
RAWALPINDI_IDS = {"4554236", "4556719"}
ISLAMABAD_EXTRA_IDS = {"6135327", "6135514"}


def assign_city(sensor_id: str, name: str, locality: str, lat, lon) -> str:
    """Decide which city a sensor belongs to using coordinates + simple overrides."""
    if sensor_id in RAWALPINDI_IDS:
        return "Rawalpindi"
    if sensor_id in ISLAMABAD_EXTRA_IDS:
        return "Islamabad"

    # Primary method: check (latitude, longitude) inside each city's bounding box
    if lat is not None and lon is not None:
        for city, (lat_min, lat_max, lon_min, lon_max) in CITY_BOXES.items():
            if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                return city

    # Fallback: use OpenAQ's locality field if it is present and meaningful
    loc_clean = (locality or "").strip()
    if loc_clean and loc_clean.upper() != "N/A":
        return loc_clean

    return "Other (Pakistan)"


def fetch_all_pakistan_sensors() -> list[dict]:
    """Download every sensor location in Pakistan (ISO='PK') from OpenAQ v3."""
    all_locations = []
    page = 1

    while True:
        resp = requests.get(
            API_URL,
            headers=HEADERS,
            params={"iso": "PK", "limit": 1000, "page": page},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        if not results:
            break

        all_locations.extend(results)
        total_found = data.get("meta", {}).get("found", 0)
        try:
            total_int = int(total_found)
        except (ValueError, TypeError):
            total_int = len(all_locations) + 1

        if len(all_locations) >= total_int or len(results) < 1000:
            break

        page += 1
        time.sleep(0.4)

    return all_locations


def main():
    print("Fetching all Pakistan sensors from OpenAQ v3...")
    raw_locations = fetch_all_pakistan_sensors()
    print(f"Downloaded {len(raw_locations)} sensor locations.")

    rows = []
    city_counts = {}

    for loc in raw_locations:
        sid = str(loc.get("id", ""))
        name = (loc.get("name") or "").strip()
        locality = (loc.get("locality") or "").strip()

        coords = loc.get("coordinates") or {}
        lat = coords.get("latitude")
        lon = coords.get("longitude")

        city = assign_city(sid, name, locality, lat, lon)
        city_counts[city] = city_counts.get(city, 0) + 1

        dt_first = ((loc.get("datetimeFirst") or {}).get("local") or "")
        dt_last = ((loc.get("datetimeLast") or {}).get("local") or "")
        provider = ((loc.get("provider") or {}).get("name") or "")

        rows.append({
            "sensor_id": sid,
            "city": city,
            "name": name,
            "locality_openaq": locality,
            "latitude": lat if lat is not None else "",
            "longitude": lon if lon is not None else "",
            "is_monitor": loc.get("isMonitor", ""),
            "provider": provider,
            "datetime_first": dt_first,
            "datetime_last": dt_last,
            "openaq_url": f"https://explore.openaq.org/locations/{sid}",
        })

    # Sort neatly by city name, then numeric sensor_id
    rows.sort(key=lambda r: (r["city"], int(r["sensor_id"]) if r["sensor_id"].isdigit() else 0))

    fieldnames = [
        "sensor_id", "city", "name", "locality_openaq",
        "latitude", "longitude", "is_monitor", "provider",
        "datetime_first", "datetime_last", "openaq_url",
    ]
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} sensors -> {OUTPUT_CSV}")
    print("\nSensor counts by city:")
    for c, cnt in sorted(city_counts.items(), key=lambda x: -x[1]):
        print(f"  {c:<22}: {cnt}")


if __name__ == "__main__":
    main()
