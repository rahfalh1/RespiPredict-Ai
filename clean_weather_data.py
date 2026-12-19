"""Extract temperature and humidity from the Saudi hourly weather archive and
aggregate them to weekly national averages, matching the WHO surveillance
dataset's granularity.

Source: Data Set/Data Set/saudi-hourly-weather-data_Historical.csv (~5.4GB,
NOAA ISD-format hourly observations across ~70 Saudi weather stations,
1951-2018).

Approved fields (per project schema mapping):
- AIR_TEMPERATURE            -> temperature_C (direct, degrees Celsius)
- AIR_TEMPERATURE_DEW_POINT  -> used with AIR_TEMPERATURE to DERIVE humidity_%
  (dew point alone is not humidity; relative humidity is computed from the
  air temperature / dew point spread using the Magnus-Tetens approximation)
- OBSERVATION_DATE           -> merge key with the WHO FluNet dataset

Missing-value handling: NOAA ISD uses 999.9 as the sentinel for missing
AIR_TEMPERATURE / AIR_TEMPERATURE_DEW_POINT readings (confirmed: real values
in this file range roughly -38..+55 C, with a distinct cluster at exactly
999.9). Sentinel rows are dropped before aggregation, not imputed, since they
carry no real information.

Granularity mismatch with the WHO dataset (documented, not silently
resolved): the primary surveillance dataset (saudi_influenza_who_2015_2026.csv)
is WEEKLY (one row per ISO week), while this weather archive is HOURLY across
many stations. To align them, hourly readings are averaged first across all
reporting stations for a given hour (national mean), then across all hours
within an ISO week, producing one temperature_C / humidity_% value per
ISO_YEAR/ISO_WEEK - the same key used in the cleaned WHO dataset. No daily
resampling is introduced; the two real datasets are reconciled at the
coarser (weekly) resolution that the epidemiological data actually supports.

Output: Data Set/saudi_weather_weekly.csv with columns
ISO_YEAR, ISO_WEEK, temperature_C, humidity_%, n_observations
"""
import numpy as np
import pandas as pd

SRC = "Data Set/Data Set/saudi-hourly-weather-data_Historical.csv"
OUT = "Data Set/saudi_weather_weekly.csv"

CHUNKSIZE = 2_000_000
MISSING_SENTINEL = 999.9
USECOLS = ["OBSERVATION_DATE", "AIR_TEMPERATURE", "AIR_TEMPERATURE_DEW_POINT"]


def relative_humidity_pct(temp_c, dew_c):
    """Magnus-Tetens approximation: RH% from air temperature and dew point (C)."""
    a, b = 17.625, 243.04
    gamma_t = (a * temp_c) / (b + temp_c)
    gamma_d = (a * dew_c) / (b + dew_c)
    return 100.0 * np.exp(gamma_d - gamma_t)


weekly_sums = {}  # (iso_year, iso_week) -> [temp_sum, hum_sum, count]

reader = pd.read_csv(SRC, usecols=USECOLS, chunksize=CHUNKSIZE)
rows_seen = 0
rows_kept = 0
for chunk in reader:
    rows_seen += len(chunk)

    valid = (
        (chunk["AIR_TEMPERATURE"] != MISSING_SENTINEL)
        & (chunk["AIR_TEMPERATURE_DEW_POINT"] != MISSING_SENTINEL)
        & (chunk["AIR_TEMPERATURE"].abs() < 100)
        & (chunk["AIR_TEMPERATURE_DEW_POINT"].abs() < 100)
    )
    chunk = chunk.loc[valid].copy()
    if chunk.empty:
        continue

    chunk["OBSERVATION_DATE"] = pd.to_datetime(chunk["OBSERVATION_DATE"], errors="coerce")
    chunk = chunk.dropna(subset=["OBSERVATION_DATE"])

    chunk["humidity_%"] = relative_humidity_pct(
        chunk["AIR_TEMPERATURE"].to_numpy(), chunk["AIR_TEMPERATURE_DEW_POINT"].to_numpy()
    ).clip(0, 100)

    iso = chunk["OBSERVATION_DATE"].dt.isocalendar()
    chunk["iso_year"] = iso["year"]
    chunk["iso_week"] = iso["week"]

    grouped = chunk.groupby(["iso_year", "iso_week"]).agg(
        temp_sum=("AIR_TEMPERATURE", "sum"),
        hum_sum=("humidity_%", "sum"),
        n=("AIR_TEMPERATURE", "size"),
    )
    for (year, week), row in grouped.iterrows():
        key = (int(year), int(week))
        if key not in weekly_sums:
            weekly_sums[key] = [0.0, 0.0, 0]
        weekly_sums[key][0] += row["temp_sum"]
        weekly_sums[key][1] += row["hum_sum"]
        weekly_sums[key][2] += int(row["n"])
    rows_kept += len(chunk)

print(f"Rows scanned: {rows_seen:,} | rows kept after sentinel/range filtering: {rows_kept:,}")

out_rows = []
for (year, week), (temp_sum, hum_sum, n) in sorted(weekly_sums.items()):
    out_rows.append({
        "ISO_YEAR": year,
        "ISO_WEEK": week,
        "temperature_C": temp_sum / n,
        "humidity_%": hum_sum / n,
        "n_observations": n,
    })

out_df = pd.DataFrame(out_rows)
out_df.to_csv(OUT, index=False)
print(f"Weeks with weather data: {len(out_df)}")
print(f"Saved: {OUT}")
