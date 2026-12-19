"""v1 - SUPERSEDED by experiments/positivity_rate/build_dataset_v2.py. Known leakage
kept here for the record: min-max scaling over the full series (train+test),
bfill on lag features (copies future values backwards), cases_roll4 includes
the current week, and linear interpolation of the 3 missing 2020 weeks uses the
week after the gap. Blank INF_ALL is also zero-filled without checking
INF_NEGATIVE. Do not use these outputs for reported results.

Build a modeling-ready dataset from REAL data only (no fabricated
environmental variables). Sources: the cleaned WHO surveillance file, joined
with real weekly temperature_C / humidity_% derived from the Saudi hourly
weather archive (see clean_weather_data.py).

Deviations from the doc's Table 3.1 schema are deliberate and documented below,
because the doc's schema (daily granularity + PM2.5/PM10) assumes data we do
not actually have:
  - Granularity: WEEKLY (native resolution of the WHO source), not daily.
  - No pm25 / pm10: no real air-quality dataset is present in this project.
    Fabricating these would violate "real data only".
  - Lag/rolling features are expressed in WEEKS (lag1/lag4/lag8, roll4), not the
    day-based lag1/lag7/lag14/roll7 in the doc, since the source has no daily data.

Steps:
1. Start from 2017-W01. 2015-2016 (3 rows total across 2 years) are too sparse
   to be part of a continuous weekly series and are dropped.
2. Reindex to a continuous ISO-week calendar. This exposes 3 genuinely missing
   weeks (2020 W32, W34, W35 - COVID-lockdown reporting gap).
3. Interpolate ONLY those 3 isolated gap weeks linearly from real neighboring
   observations (same technique the doc itself specifies in 3.4.1) - not
   invented data, a standard estimate bounded by real adjacent weeks.
4. Merge real weekly temperature_C / humidity_% from
   Data Set/saudi_weather_weekly.csv on (ISO_YEAR, ISO_WEEK). The weather
   archive only covers up to ~2018-2019, so weeks after that have no real
   station readings; those are forward-filled from the last real observed
   week rather than fabricated, and flagged via weather_is_filled (see below).
5. Engineer lag/rolling features and positivity rate from the real counts.
6. Min-Max normalize the target and predictors.
7. Chronological 80/20 split (matches doc 3.4.5 - no shuffling, no leakage).
"""
import pandas as pd

SRC = "Data Set/saudi_influenza_who_2015_2026_cleaned.csv"
WEATHER_SRC = "Data Set/saudi_weather_weekly.csv"

df = pd.read_csv(SRC, parse_dates=["ISO_WEEKSTARTDATE"])
df = df[df["ISO_YEAR"] >= 2017].sort_values("ISO_WEEKSTARTDATE").reset_index(drop=True)

# --- Reindex to continuous weekly calendar, exposing real gaps ---
full_weeks = pd.date_range(df["ISO_WEEKSTARTDATE"].min(), df["ISO_WEEKSTARTDATE"].max(), freq="7D")
df = df.set_index("ISO_WEEKSTARTDATE").reindex(full_weeks)
df.index.name = "ISO_WEEKSTARTDATE"

gap_weeks = df[df["INF_ALL"].isna()].index.tolist()
print(f"Real gap weeks found (interpolated from neighbors): {[d.date().isoformat() for d in gap_weeks]}")

count_cols = ["SPEC_PROCESSED_NB", "SPEC_RECEIVED_NB", "AH1", "AH1N12009", "AH3",
              "ANOTSUBTYPED", "INF_A", "BVIC_NODEL", "BNOTDETERMINED", "INF_B",
              "INF_ALL", "INF_NEGATIVE", "RSV"]
df[count_cols] = df[count_cols].interpolate(method="linear").round().astype(int)
df["ISO_YEAR"] = df.index.isocalendar().year
df["ISO_WEEK"] = df.index.isocalendar().week
df["COUNTRY_AREA_TERRITORY"] = df["COUNTRY_AREA_TERRITORY"].ffill()
df = df.reset_index()  # ISO_WEEKSTARTDATE back to a column before merging

# --- Merge real weekly weather (temperature_C, humidity_%) on ISO_YEAR/ISO_WEEK ---
weather = pd.read_csv(WEATHER_SRC)
df = df.merge(weather[["ISO_YEAR", "ISO_WEEK", "temperature_C", "humidity_%"]],
               on=["ISO_YEAR", "ISO_WEEK"], how="left")

# Real station coverage ends partway through the flu series (archive runs out
# ~2018-2019). Rather than fabricate readings for uncovered weeks, carry the
# last real observed week forward and flag it - so downstream analysis can
# tell real vs carried-forward weather apart, same transparency principle as
# rsv_surveillance_active below.
df["weather_is_filled"] = df["temperature_C"].isna().astype(int)
df[["temperature_C", "humidity_%"]] = df[["temperature_C", "humidity_%"]].ffill()
n_filled = df["weather_is_filled"].sum()
print(f"Weeks with real weather data: {len(df) - n_filled} | forward-filled (no station coverage): {n_filled}")

# --- Derived real signal already used in the earlier analysis ---
df["positivity_rate"] = df["INF_ALL"] / df["SPEC_PROCESSED_NB"].replace(0, pd.NA)
df["positivity_rate"] = df["positivity_rate"].fillna(0.0)

# --- Note on RSV: real coverage only starts ~2022 (surveillance was expanded,
# not that RSV was truly absent before). Kept as a raw feature but flagged -
# do NOT treat pre-2022 RSV=0 as a confirmed true zero in analysis/reporting.
df["rsv_surveillance_active"] = (df["ISO_YEAR"] >= 2022).astype(int)

# --- Target: total influenza-positive count (INF_ALL), the real primary signal ---
target_raw = df["INF_ALL"].astype(float)
df["respiratory_cases"] = (target_raw - target_raw.min()) / (target_raw.max() - target_raw.min())

# --- Lag / rolling features on the REAL target, weekly granularity ---
df["cases_lag1"] = df["respiratory_cases"].shift(1)   # 1 week earlier
df["cases_lag4"] = df["respiratory_cases"].shift(4)   # ~1 month earlier
df["cases_lag8"] = df["respiratory_cases"].shift(8)   # ~2 months earlier
df["cases_roll4"] = df["respiratory_cases"].rolling(4).mean()  # 4-week rolling mean

lag_cols = ["cases_lag1", "cases_lag4", "cases_lag8", "cases_roll4"]
df[lag_cols] = df[lag_cols].bfill()  # same backfill technique as doc 3.4.1

final_cols = ["ISO_WEEKSTARTDATE", "ISO_YEAR", "ISO_WEEK", "respiratory_cases",
              "INF_ALL", "INF_A", "INF_B", "RSV", "positivity_rate",
              "rsv_surveillance_active", "temperature_C", "humidity_%",
              "weather_is_filled", "cases_lag1", "cases_lag4", "cases_lag8",
              "cases_roll4", "SPEC_PROCESSED_NB"]
df = df[final_cols]

assert df.isna().sum().sum() == 0, "unexpected missing values remain"

split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].reset_index(drop=True)
test_df = df.iloc[split_idx:].reset_index(drop=True)

train_df.to_csv("Data Set/flu_train_real.csv", index=False)
test_df.to_csv("Data Set/flu_test_real.csv", index=False)

print(f"Rows total: {len(df)} ({df['ISO_WEEKSTARTDATE'].min().date()} to {df['ISO_WEEKSTARTDATE'].max().date()})")
print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")
print(df.head())
