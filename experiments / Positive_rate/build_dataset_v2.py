"""Build dataset v2 for the positivity-rate experiment, straight from the RAW
WHO FluNet export (not from the v1 cleaned file), so every missing value is
classified by *why* it is missing instead of being set to 0.

Run from the repo root:
    python experiments/positivity_rate/build_dataset_v2.py

Outputs (Data Set/v2/):
    flu_weekly_v2.csv        one row per ISO week, 2017-W01 .. last week, with
                             explicit status flags (see columns below)
    data_quality_v2.json     the counts quoted in the technical plan

Key decisions (each one is checked against the data, the numbers are printed):

1. Accounting identity. In this export INF_ALL + INF_NEGATIVE == SPEC_PROCESSED_NB
   holds exactly in most rows. So a blank INF_ALL is only a *real* zero when
   INF_NEGATIVE == SPEC_PROCESSED_NB (every processed specimen was negative).
   Those rows get INF_ALL = 0 with inf_all_status = "implied_zero".
   Rows where SPEC_PROCESSED_NB and INF_NEGATIVE are also blank are "unknown"
   (NaN), never 0.
2. The calendar is reindexed to every ISO week (2020 has 53 ISO weeks). Weeks
   that are absent from the export are "missing_week" (NaN), not interpolated
   here; models decide how to treat them.
3. positivity_rate = INF_ALL / SPEC_PROCESSED_NB. When fewer than MIN_SPECIMENS
   specimens were processed the ratio is too noisy to be a training/eval target
   (1 specimen -> 0% or 100%), so target_valid = 0 but the value is kept.
4. Subtype columns are not reported consistently over time (AH3 starts 2019-09,
   BVIC_NODEL starts 2022-05, AH1 has 3 values). Their blanks are "not
   subtyped / not reported", not 0. v2 keeps only the INF_A / INF_B totals,
   which always satisfy INF_A + INF_B == INF_ALL and subtype sums exactly.
5. Weather comes from two sources with a level shift at 2019-W22 (NOAA stations
   -> Open-Meteo 8 cities). We add week-of-year anomalies computed per source
   so that the source switch does not look like a climate change to the model.
   The climatology for each source uses only years before VAL_START
   (config.CLIM_WINDOW), so anomalies carry no information from the
   validation/calibration period (2023) or the test period (2024+).
6. INF_ALL_raw keeps the export value untouched (NaN stays NaN) and
   inf_all_zero_inferred marks the zeros derived from the identity, so the
   original and the derived values can always be told apart.
"""
import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLIM_WINDOW, MIN_SPECIMENS, VAL_START  # noqa: E402
from weather import add_anomalies  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "Data Set" / "Data Set" / "saudi_influenza_who_2015_2026.csv"
WEATHER = ROOT / "Data Set" / "saudi_weather_weekly.csv"
OUT_DIR = ROOT / "Data Set" / "v2"
START_YEAR = 2017
# Anomaly climatology must not see the validation or test periods
assert all(b < VAL_START.year for _, b in CLIM_WINDOW.values())

OUT_DIR.mkdir(parents=True, exist_ok=True)
raw = pd.read_csv(RAW, encoding="utf-8-sig", parse_dates=["ISO_WEEKSTARTDATE"])
raw = raw[raw["ISO_YEAR"] >= START_YEAR].sort_values("ISO_WEEKSTARTDATE")
report = {"rows_raw_from_2017": int(len(raw))}

# --- Facts that justify the decisions above ---------------------------------
known = raw["SPEC_PROCESSED_NB"].notna() & raw["INF_NEGATIVE"].notna()
identity_ok = (raw["INF_ALL"].fillna(0) + raw["INF_NEGATIVE"] == raw["SPEC_PROCESSED_NB"])[known]
report["identity_inf_all_plus_negative_eq_processed"] = f"{int(identity_ok.sum())}/{int(known.sum())}"
report["received_eq_processed"] = int((raw["SPEC_RECEIVED_NB"] == raw["SPEC_PROCESSED_NB"]).sum())
report["received_gt_processed"] = int((raw["SPEC_RECEIVED_NB"] > raw["SPEC_PROCESSED_NB"]).sum())
report["processed_over_received_median"] = round(float((raw["SPEC_PROCESSED_NB"] / raw["SPEC_RECEIVED_NB"]).median()), 4)
report["corr_received_processed"] = round(float(raw[["SPEC_RECEIVED_NB", "SPEC_PROCESSED_NB"]].corr().iloc[0, 1]), 4)
fa = raw[["INF_A", "INF_B", "INF_ALL"]].fillna(0)
report["inf_a_plus_inf_b_eq_inf_all"] = f"{int((fa['INF_A'] + fa['INF_B'] == fa['INF_ALL']).sum())}/{len(raw)}"
report["subtype_first_reported"] = {
    c: str(raw.loc[raw[c].notna(), "ISO_WEEKSTARTDATE"].min().date())
    for c in ["AH1", "AH1N12009", "AH3", "ANOTSUBTYPED", "BVIC_NODEL", "BNOTDETERMINED", "RSV"]
}

# --- Classify INF_ALL ---------------------------------------------------------
df = raw.set_index("ISO_WEEKSTARTDATE")
df["INF_ALL_raw"] = df["INF_ALL"]  # original export value, NaN kept, never modified
status = pd.Series("reported", index=df.index)
blank = df["INF_ALL"].isna()
implied_zero = blank & df["SPEC_PROCESSED_NB"].notna() & (df["INF_NEGATIVE"] == df["SPEC_PROCESSED_NB"])
status[implied_zero] = "implied_zero"
status[blank & ~implied_zero] = "unknown"
df["INF_ALL"] = df["INF_ALL"].where(~implied_zero, 0)
for c in ["INF_A", "INF_B"]:
    # A/B are only zero when INF_ALL is known; otherwise unknown
    df[c] = df[c].where(df[c].notna() | df["INF_ALL"].isna(), 0)
df["inf_all_status"] = status
df["inf_all_zero_inferred"] = implied_zero.astype(int)  # 1 = zero derived from PROCESSED - NEGATIVE

# --- Continuous ISO-week calendar --------------------------------------------
full = pd.date_range(df.index.min(), df.index.max(), freq="7D", name="ISO_WEEKSTARTDATE")
df = df.reindex(full)
df["inf_all_status"] = df["inf_all_status"].fillna("missing_week")
df["inf_all_zero_inferred"] = df["inf_all_zero_inferred"].fillna(0).astype(int)
iso = df.index.isocalendar()
df["ISO_YEAR"], df["ISO_WEEK"] = iso["year"].astype(int), iso["week"].astype(int)
report["inf_all_status_counts"] = df["inf_all_status"].value_counts().to_dict()
report["missing_weeks"] = [f"{d.isocalendar()[0]}-W{d.isocalendar()[1]:02d}" for d in df.index[df["inf_all_status"] == "missing_week"]]
report["unknown_weeks"] = [f"{d.isocalendar()[0]}-W{d.isocalendar()[1]:02d}" for d in df.index[df["inf_all_status"] == "unknown"]]
report["implied_zero_weeks"] = int(implied_zero.sum())

# --- Target -------------------------------------------------------------------
df["positivity_rate"] = df["INF_ALL"] / df["SPEC_PROCESSED_NB"]
df["low_volume"] = (df["SPEC_PROCESSED_NB"] < MIN_SPECIMENS).astype(int)
df["target_valid"] = (df["positivity_rate"].notna() & (df["low_volume"] == 0)).astype(int)
report["low_volume_weeks(<%d specimens)" % MIN_SPECIMENS] = int(df["low_volume"].sum())
report["target_valid_weeks"] = int(df["target_valid"].sum())
report["target_valid_but_zero"] = int(((df["target_valid"] == 1) & (df["positivity_rate"] == 0)).sum())
# Composition of positives: only defined when there are positives
df["share_A"] = df["INF_A"] / df["INF_ALL"].where(df["INF_ALL"] > 0)
df["log_tests"] = np.log1p(df["SPEC_PROCESSED_NB"])
df["log_received"] = np.log1p(df["SPEC_RECEIVED_NB"])
df["rsv_reported"] = df["RSV"].notna().astype(int)  # RSV blank before 2022 = not under surveillance

# --- Weather + per-source anomalies -------------------------------------------
w, _ = add_anomalies(pd.read_csv(WEATHER), CLIM_WINDOW)
seam = (w[w["source"] == "open-meteo"].query("2019 <= ISO_YEAR <= 2022").groupby("ISO_WEEK")[["temperature_C", "humidity_%"]].mean()
        - w[w["source"] == "noaa"].query("2010 <= ISO_YEAR <= 2018").groupby("ISO_WEEK")[["temperature_C", "humidity_%"]].mean())
report["weather_source_offset_openmeteo_minus_noaa"] = {k: round(float(v), 2) for k, v in seam.mean().items()}
df = df.reset_index().merge(
    w[["ISO_YEAR", "ISO_WEEK", "temperature_C", "humidity_%", "temp_anom", "hum_anom", "source"]].rename(columns={"source": "weather_source"}),
    on=["ISO_YEAR", "ISO_WEEK"], how="left")
report["weeks_without_weather"] = int(df["temperature_C"].isna().sum())

cols = ["ISO_WEEKSTARTDATE", "ISO_YEAR", "ISO_WEEK", "inf_all_status", "inf_all_zero_inferred",
        "target_valid", "low_volume", "positivity_rate", "INF_ALL_raw", "INF_ALL", "INF_A", "INF_B", "INF_NEGATIVE", "SPEC_PROCESSED_NB", "SPEC_RECEIVED_NB",
        "share_A", "log_tests", "log_received", "RSV", "rsv_reported",
        "temperature_C", "humidity_%", "temp_anom", "hum_anom", "weather_source"]
df[cols].to_csv(OUT_DIR / "flu_weekly_v2.csv", index=False)
(OUT_DIR / "data_quality_v2.json").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=2, default=str))
