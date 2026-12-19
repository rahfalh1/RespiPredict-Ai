"""Per-source week-of-year weather anomalies.

The two weather sources (NOAA stations up to 2019-W21, Open-Meteo 8-city
reanalysis afterwards) differ in level, so each source gets its own
climatology. A climatology may only use years that end before VAL_START:
otherwise the validation/calibration or the test weeks would shape the
baseline that their own anomalies are measured against (checked in
test_no_leakage.py by scrambling those weeks).
"""
import pandas as pd

VARS = {"temperature_C": "temp_anom", "humidity_%": "hum_anom"}


def climatology(w, clim_window):
    out = {}
    for src, (a, b) in clim_window.items():
        m = (w["source"] == src) & w["ISO_YEAR"].between(a, b)
        out[src] = w[m].groupby("ISO_WEEK")[list(VARS)].mean()
    return out


def add_anomalies(w, clim_window):
    w = w.copy()
    clim = climatology(w, clim_window)
    for src, c in clim.items():
        m = w["source"] == src
        ref = c.reindex(w.loc[m, "ISO_WEEK"])
        for var, anom in VARS.items():
            w.loc[m, anom] = w.loc[m, var].to_numpy() - ref[var].to_numpy()
    return w, clim
