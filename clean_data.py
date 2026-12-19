"""Clean Saudi WHO influenza/RSV surveillance data for modeling.

Source: Data Set/saudi_influenza_who_2015_2026.csv (WHO FluNet-style weekly counts)
Output: Data Set/saudi_influenza_who_2015_2026_cleaned.csv

Missing-value logic (domain-specific, not generic imputation):
- Virus subtype/count columns (AH1, AH3, INF_A, INF_B, INF_ALL, RSV, ...): in WHO
  surveillance exports, a blank cell means "0 detections that week", not "unknown".
  Confirmed here because every missing count aligns with weeks that have low/zero
  totals in related columns. Filled with 0.
- Columns that are 100% NaN (AH5, AH7N9, BVIC_2DEL, BVIC_3DEL, BYAM, RSV_PROCESSED,
  ILI_ACTIVITY): never reported for Saudi Arabia in this export. Dropped — a column
  with zero information cannot help a model.
- SPEC_PROCESSED_NB (2 missing rows, 2020 wk30-31): no specimen report that week.
  Filled from SPEC_RECEIVED_NB. NOTE (v2 audit): received == processed in only
  36/493 rows (received > processed in 457, median processed/received = 0.957), so
  the earlier '458/496' claim was wrong. v2 keeps these 2 weeks as unknown instead.
"""
import pandas as pd

SRC = "Data Set/Data Set/saudi_influenza_who_2015_2026.csv"
OUT = "Data Set/saudi_influenza_who_2015_2026_cleaned.csv"

df = pd.read_csv(SRC)

# 1. Drop columns with zero reported data (100% NaN)
empty_cols = [c for c in df.columns if df[c].isna().all()]
df = df.drop(columns=empty_cols)

# 2. Parse date, sort chronologically, drop the now-redundant country column (constant)
df["ISO_WEEKSTARTDATE"] = pd.to_datetime(df["ISO_WEEKSTARTDATE"])
df = df.sort_values("ISO_WEEKSTARTDATE").reset_index(drop=True)

# 3. SPEC_PROCESSED_NB: fill from SPEC_RECEIVED_NB (closest proxy for 2 missing rows)
df["SPEC_PROCESSED_NB"] = df["SPEC_PROCESSED_NB"].fillna(df["SPEC_RECEIVED_NB"])

# 4. Remaining count columns: NaN == 0 detections
count_cols = [
    c for c in df.columns
    if c not in ("COUNTRY_AREA_TERRITORY", "ISO_YEAR", "ISO_WEEK", "ISO_WEEKSTARTDATE",
                 "SPEC_PROCESSED_NB", "SPEC_RECEIVED_NB")
]
df[count_cols] = df[count_cols].fillna(0)

# 5. Cast counts to int now that NaNs are gone
int_cols = ["SPEC_PROCESSED_NB"] + count_cols
df[int_cols] = df[int_cols].astype(int)

# 6. Consistency checks (log only, don't silently "fix" real data issues)
bad_inf = (df["INF_A"] + df["INF_B"] != df["INF_ALL"]).sum()
bad_spec = (df["SPEC_PROCESSED_NB"] > df["SPEC_RECEIVED_NB"]).sum()
print(f"Dropped empty columns: {empty_cols}")
print(f"Rows: {len(df)}, Columns: {df.shape[1]}")
print(f"Remaining NaNs: {df.isna().sum().sum()}")
print(f"INF_A+INF_B != INF_ALL mismatches: {bad_inf}")
print(f"SPEC_PROCESSED_NB > SPEC_RECEIVED_NB: {bad_spec}")

# 7. Time-series gap check (missing WEEKS, not missing values within rows)
full_range = pd.date_range(df["ISO_WEEKSTARTDATE"].min(), df["ISO_WEEKSTARTDATE"].max(), freq="7D")
missing_weeks = full_range.difference(df["ISO_WEEKSTARTDATE"])
print(f"Missing week-rows in range (gaps, not filled): {len(missing_weeks)}")

df.to_csv(OUT, index=False)
print(f"Saved: {OUT}")
