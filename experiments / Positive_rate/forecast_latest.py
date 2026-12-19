"""Operational forecast from the last observed week, as the dashboard shows it.
Run after run_experiment.py:
    python experiments/positivity_rate/forecast_latest.py

For each horizon the configuration chosen on validation is refitted on all
weeks whose target is already observed, and the forecast for week last+h gets
a level-scaled rolling conformal interval built from the 104 most recent
realised errors (divided by max(y(origin), 2%)) of that same configuration (from results/predictions.csv).

Output: results/forecast_latest.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import conformal_quantile  # noqa: E402
from config import HORIZONS, PI_LEVELS, PI_ROLLING_WINDOW  # noqa: E402
from features import build_features, frame_for, load_v2  # noqa: E402
from models import run_any  # noqa: E402
from config import PI_SCALE_FLOOR, VAL_START  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"

if __name__ == "__main__":
    df = load_v2()
    F, y = build_features(df)
    sel = pd.read_csv(OUT / "selection.csv")
    sel["params"] = sel["params"].fillna("-")
    P = pd.read_csv(OUT / "predictions.csv", parse_dates=["origin", "target_date"])
    P["params"] = P["params"].fillna("-")
    last = df.index.max()
    rows = []
    for h in HORIZONS:
        r = sel[(sel.h == h) & (sel.role == "selected")].iloc[0]
        X = frame_for(F, y, h, df)
        if r.model == "Ensemble":   # member weights need the members' realised forecasts
            origins = list(X.index[(X["target_date"] >= VAL_START) & X["target"].notna()]) + [last]
        else:
            origins = [last]
        o = run_any(X, y, h, r.to_dict(), origins, sel, require_actual=False).iloc[-1]
        anchor = max(X.loc[last, "anchor"], PI_SCALE_FLOOR)
        past = P[(P.h == h) & (P.model == r.model) & (P.features == r.features)
                 & (P.train_excl_covid == r.train_excl_covid) & (P.params == r.params)].sort_values("target_date")
        past = past.join(X["anchor"].clip(lower=PI_SCALE_FLOOR).rename("scale"), on="origin")
        res = ((past.actual - past.pred).abs() / past.scale).iloc[-PI_ROLLING_WINDOW:]   # level-scaled
        row = {"origin": last.date(), "h": h, "target_week": (last + pd.Timedelta(weeks=h)).date(),
               "model": f"{r.model} [{r.features}, {r.params}]", "forecast_pct": 100 * o.pred,
               "last_observed_pct": 100 * y.dropna().iloc[-1]}
        for lvl in PI_LEVELS:
            q = conformal_quantile(res, lvl) * anchor
            row[f"lo{int(lvl * 100)}_pct"] = 100 * max(0.0, o.pred - q)
            row[f"hi{int(lvl * 100)}_pct"] = 100 * min(1.0, o.pred + q)
        rows.append(row)
    out = pd.DataFrame(rows).round(3)
    out.to_csv(OUT / "forecast_latest.csv", index=False)
    print(out.to_string(index=False))
