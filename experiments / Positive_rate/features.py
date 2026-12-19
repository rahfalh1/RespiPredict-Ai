"""Leakage-safe feature and target construction for the v2 positivity experiment.

Contract (enforced by test_no_leakage.py):
  * build_features(df) row t uses only rows <= t of df.
  * frame_for(...) row t has target y(t+h); target_date = t + h weeks.
  * train_rows(X, t) returns only rows whose target_date <= t, i.e. targets
    already observed at the forecast origin.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import COVID

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data Set" / "v2" / "flu_weekly_v2.csv"


def load_v2(path=DATA):
    return pd.read_csv(path, parse_dates=["ISO_WEEKSTARTDATE"]).set_index("ISO_WEEKSTARTDATE")


def observed_target(df):
    """positivity_rate where it is a usable observation, NaN otherwise."""
    return df["positivity_rate"].where(df["target_valid"] == 1)


def build_features(df):
    y = observed_target(df)
    F = pd.DataFrame(index=df.index)
    for k in range(4):
        F[f"pos_lag{k}"] = y.shift(k)  # lag0 = week t itself, already observed at origin t
    F["pos_roll4"] = y.rolling(4, min_periods=2).mean()  # weeks t-3..t, no centring
    F["pos_diff1"] = y - y.shift(1)
    F["obs_missing"] = y.isna().astype(int)
    F["share_A_lag0"] = df["share_A"]
    F["share_A_roll4"] = df["share_A"].rolling(4, min_periods=1).mean()
    F["log_tests_lag0"] = df["log_tests"]
    F["tests_growth"] = df["log_tests"] - df["log_tests"].shift(1)
    F["temp_anom"] = df["temp_anom"]
    F["hum_anom"] = df["hum_anom"]
    F["temp_anom_roll4"] = df["temp_anom"].rolling(4, min_periods=1).mean()
    F["hum_anom_roll4"] = df["hum_anom"].rolling(4, min_periods=1).mean()
    F["covid"] = ((df.index >= COVID[0]) & (df.index <= COVID[1])).astype(int)
    return F, y


FEATURE_SETS = {"F1_positivity_lags": ["pos_lag0", "pos_lag1", "pos_lag2", "pos_lag3", "pos_roll4",
                                       "pos_diff1", "obs_missing", "covid"]}
FEATURE_SETS["F2_+composition_tests"] = FEATURE_SETS["F1_positivity_lags"] + [
    "share_A_lag0", "share_A_roll4", "log_tests_lag0", "tests_growth"]
FEATURE_SETS["F3_+weather"] = FEATURE_SETS["F2_+composition_tests"] + [
    "temp_anom", "hum_anom", "temp_anom_roll4", "hum_anom_roll4"]
SEASONAL = ["woy_sin", "woy_cos"]  # calendar week of the TARGET week: known in advance


def frame_for(F, y, h, df=None):
    """Row t: features of week t, target y(t+h), target_date t+h.
    anchor   = persistence forecast (y(t), or the 4-week mean if y(t) is missing), known at t
    n_target = specimens of the target week; used only as a training weight for rows
               whose target is already observed (never as a feature)."""
    X = F.copy()
    X["anchor"] = X["pos_lag0"].fillna(X["pos_roll4"])
    if df is not None:
        X["n_target"] = df["SPEC_PROCESSED_NB"].shift(-h)
    tdate = X.index + pd.Timedelta(weeks=h)
    woy = pd.Index(tdate).isocalendar().week.to_numpy()
    X["woy_sin"], X["woy_cos"] = np.sin(2 * np.pi * woy / 52.18), np.cos(2 * np.pi * woy / 52.18)
    X["target"] = y.shift(-h)
    X["target_date"] = tdate
    return X


def train_rows(X, t, exclude_covid=False):
    tr = X[(X["target_date"] <= t) & X["target"].notna()]
    if exclude_covid:
        tr = tr[~((tr["target_date"] >= COVID[0]) & (tr["target_date"] <= COVID[1]))]
    return tr
