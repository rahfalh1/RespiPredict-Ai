"""Sensitivity of the results to the minimum-specimens rule (MIN_SPECIMENS = 10).
Run after run_experiment.py:
    python experiments/positivity_rate/sensitivity_min_specimens.py

For every threshold the target/lag mask is recomputed (weeks with fewer
processed specimens become NaN as targets and as lag features), and the
configurations chosen on validation with the default threshold are re-run.
Every week from 2023 on has >= 30 specimens, so the validation and test
weeks that are scored are identical across thresholds: only the training
data (and lag features in early years) change.

Output: results/sensitivity_min_specimens.csv
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import HORIZONS, TEST_START, VAL_START  # noqa: E402
from features import build_features, frame_for, load_v2, train_rows  # noqa: E402
from models import run_any  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
THRESHOLDS = [1, 5, 10, 20, 30, 50]


def with_threshold(df, k):
    d = df.copy()
    d["low_volume"] = (d["SPEC_PROCESSED_NB"] < k).astype(int)
    d["target_valid"] = (d["positivity_rate"].notna() & (d["low_volume"] == 0)).astype(int)
    return d


def job(df, k, h, r, sel):
    d = with_threshold(df, k)
    F, y = build_features(d)
    X = frame_for(F, y, h, d)
    origins = X.index[(X["target_date"] >= VAL_START) & X["target"].notna()]
    o = run_any(X, y, h, r, origins, sel)
    o["period"] = (o["target_date"] >= TEST_START).map({True: "test", False: "validation"})
    t0 = X.index[X.target_date < TEST_START].max()
    out = {"min_specimens": k, "h": h, "role": r["role"], "model": r["model"], "features": r["features"],
           "params": r["params"], "excluded_weeks": int((d["target_valid"] == 0).sum()),
           "train_rows_at_test_start": len(train_rows(X, t0)), "scored_test_weeks": int((o.period == "test").sum())}
    for p in ("validation", "test"):
        q = o[o.period == p]
        out[f"MAE_{p}_pp"] = 100 * (q.pred - q.actual).abs().mean()
    return out


if __name__ == "__main__":
    df = load_v2()
    sel = pd.read_csv(OUT / "selection.csv")
    sel["params"] = sel["params"].fillna("-")
    roles = sel[sel.role.isin(["selected", "best_Ridge", "best_RandomForest", "reference_Ridge"])]
    roles = roles.drop_duplicates(["h", "model", "features", "train_excl_covid", "params"])
    pers = pd.DataFrame([{"h": h, "role": "baseline", "model": "persistence", "features": "baseline",
                          "train_excl_covid": False, "params": "-"} for h in HORIZONS])
    roles = pd.concat([pers, roles])
    res = Parallel(n_jobs=-1)(delayed(job)(df, k, r.h, r.to_dict(), sel) for k in THRESHOLDS for _, r in roles.iterrows())
    out = pd.DataFrame(res).round(4).sort_values(["h", "role", "model", "min_specimens"])
    out.to_csv(OUT / "sensitivity_min_specimens.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
