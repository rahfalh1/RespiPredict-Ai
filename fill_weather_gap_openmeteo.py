"""Fill the weather-data gap (2019 W22 onward) with REAL historical weather
from the Open-Meteo Historical Weather API (free, no API key, archive-api.
open-meteo.com), instead of carrying the last known week forward.

Why this exists: clean_weather_data.py extracts real station readings from
Data Set/Data Set/saudi-hourly-weather-data_Historical.csv, but that NOAA ISD
archive stops at 2019 W21. build_modeling_dataset.py forward-filled everything
after that (flagged via weather_is_filled=1), which is transparent but not
accurate - the value never changes across ~373 weeks regardless of season.
This script replaces those forward-filled weeks with real observations.

Approach:
- Query 8 major Saudi cities spread across the country (roughly matching the
  geographic spread of stations in the original NOAA archive: Riyadh, Jeddah,
  Dammam, Abha, Tabuk, Hail, Najran, Jazan) for hourly temperature_2m and
  relative_humidity_2m, 2019-05-20 to 2026-07-19 (covers the gap with a
  small buffer on both ends).
- Aggregate hourly -> weekly mean per city, then average across the 8 cities
  to approximate the same "national mean across stations" methodology used
  in clean_weather_data.py for the real NOAA-derived weeks.
- Overwrite Data Set/saudi_weather_weekly.csv rows for (ISO_YEAR, ISO_WEEK)
  keys that previously had no real NOAA coverage, keeping the original NOAA
  rows untouched. Re-running build_modeling_dataset.py afterward will pick
  up these as real weeks (weather_is_filled=0) instead of forward-filled.
"""
import time

import pandas as pd
import requests

CITIES = {
    "Riyadh": (24.7136, 46.6753),
    "Jeddah": (21.4858, 39.1925),
    "Dammam": (26.4207, 50.0888),
    "Abha": (18.2164, 42.5053),
    "Tabuk": (28.3998, 36.5715),
    "Hail": (27.5114, 41.7208),
    "Najran": (17.4924, 44.1277),
    "Jazan": (16.8892, 42.5611),
}

START_DATE = "2019-05-20"
END_DATE = "2026-07-19"
WEATHER_OUT = "Data Set/saudi_weather_weekly.csv"

API_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_city_hourly(name, lat, lon):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": "temperature_2m,relative_humidity_2m",
        "timezone": "auto",
    }
    resp = requests.get(API_URL, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()["hourly"]
    df = pd.DataFrame({
        "time": pd.to_datetime(data["time"]),
        "temperature_C": data["temperature_2m"],
        "humidity_%": data["relative_humidity_2m"],
    })
    df["city"] = name
    return df


all_hourly = []
for name, (lat, lon) in CITIES.items():
    print(f"Fetching {name} ({lat}, {lon})...")
    df = fetch_city_hourly(name, lat, lon)
    all_hourly.append(df)
    time.sleep(1)  # be polite to the free API

hourly = pd.concat(all_hourly, ignore_index=True)
hourly = hourly.dropna(subset=["temperature_C", "humidity_%"])

iso = hourly["time"].dt.isocalendar()
hourly["ISO_YEAR"] = iso["year"]
hourly["ISO_WEEK"] = iso["week"]

# Mean per city per week first, then mean across cities (national estimate),
# matching the "average across all reporting stations" approach used for the
# real NOAA-derived weeks in clean_weather_data.py.
per_city_weekly = hourly.groupby(["ISO_YEAR", "ISO_WEEK", "city"]).agg(
    temperature_C=("temperature_C", "mean"),
    humidity_pct=("humidity_%", "mean"),
).reset_index()

national_weekly = per_city_weekly.groupby(["ISO_YEAR", "ISO_WEEK"]).agg(
    temperature_C=("temperature_C", "mean"),
    **{"humidity_%": ("humidity_pct", "mean")},
).reset_index()
national_weekly["n_observations"] = None  # not comparable to hourly station counts
national_weekly["source"] = "open-meteo"

existing = pd.read_csv(WEATHER_OUT)
existing["source"] = "noaa"

# Keep NOAA weeks as-is; add Open-Meteo weeks only where NOAA had no real coverage
existing_keys = set(zip(existing["ISO_YEAR"], existing["ISO_WEEK"]))
new_weeks = national_weekly[
    ~national_weekly.apply(lambda r: (r["ISO_YEAR"], r["ISO_WEEK"]) in existing_keys, axis=1)
]

combined = pd.concat([existing, new_weeks], ignore_index=True)
combined = combined.sort_values(["ISO_YEAR", "ISO_WEEK"]).reset_index(drop=True)
combined.to_csv(WEATHER_OUT, index=False)

print(f"NOAA weeks (unchanged): {len(existing)}")
print(f"Open-Meteo weeks added: {len(new_weeks)}")
print(f"Total weeks in {WEATHER_OUT}: {len(combined)}")
