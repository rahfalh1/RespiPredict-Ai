"""Positivity-rate forecasting experiment (final: train / validation / test).

Run from the repo root (after build_dataset_v2.py):
    python experiments/positivity_rate/run_experiment.py          # all models
    python experiments/positivity_rate/run_experiment.py --fast   # skip LSTM

Task: at the end of week t, forecast positivity_rate of week t+h (h = 1, 2, 4).
Only information observed up to week t is a feature (features.py).

Split by target week (config.py):
    train       target < 2022-01-03   used only for fitting
    validation  2022-2023             every candidate (model x feature set x target
                                      form x weights, ensembles) is scored; the final
                                      configuration per horizon is chosen HERE, by
                                      validation MAE only
    test        2024-01-01 ..         reported for the configurations chosen on
                                      validation (and the fixed reference setups chosen
                                      in advance). Test metrics of all other candidates
                                      go to a separate *_EXPLORATORY file and never
                                      feed selection.

Evaluation inside validation and test is rolling origin: for every origin t each
model is (re)fitted only on rows whose target week is <= t (features.train_rows).

Outputs (experiments/positivity_rate/results/):
    metrics_validation.csv, selection.csv, metrics_test.csv,
    metrics_test_all_candidates_EXPLORATORY.csv, predictions.csv, forecasts.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import HORIZONS, TEST_START, VAL_START  # noqa: E402
from features import build_features, frame_for, load_v2  # noqa: E402
from models import (BASELINES, KEYCOLS as KEY, REFERENCE, candidates, ensemble_forecast, params_str,  # noqa: E402
                    run_config, score, select_on_validation)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
FAST = "--fast" in sys.argv


def one(X, y_obs, h, cand, origins):
    o = run_config(X, y_obs, h, cand, origins)
    o["h"], o["model"], o["features"] = h, cand["model"], cand["features"]
    o["train_excl_covid"], o["params"] = cand["excl_covid"], params_str(cand["params"])
    return o


def metrics(P, period):
    rows = []
    for k, g in P[P["period"] == period].groupby(KEY):
        rows.append({**dict(zip(KEY, k)), **score(g)})
    m = pd.DataFrame(rows)
    pers = m[m["model"] == "persistence"].set_index("h")
    m["skill_MAE_vs_persistence"] = 1 - m["MAE_pp"] / m["h"].map(pers["MAE_pp"])
    m["skill_RMSE_vs_persistence"] = 1 - m["RMSE_pp"] / m["h"].map(pers["RMSE_pp"])
    return m.round(4).sort_values(["h", "MAE_pp"])


def add_ensembles(P):
    """Ensemble candidates. Members are the validation-best setup of each family
    (chosen on validation only), plus persistence and SARIMAX; the reference
    ensemble uses the fixed F2/level/unweighted Ridge and LightGBM."""
    mval = metrics(P, "validation")
    ref = params_str({"target": REFERENCE["target"], "weighted": REFERENCE["weighted"]})
    out = []
    for h in HORIZONS:
        g = mval[mval.h == h]
        pick = {}
        for fam in ("Ridge", "ElasticNet", "LightGBM", "RandomForest"):
            pick[fam] = g[g.model == fam].iloc[0]
            pick[fam + "_ref"] = g[(g.model == fam) & (g.features == REFERENCE["features"]) & (g.params == ref)].iloc[0]
        for b in ("persistence", "SARIMAX"):
            pick[b] = g[g.model == b].iloc[0]

        def series(r):
            q = P[(P.h == h) & (P.model == r.model) & (P.features == r.features) & (P.params == r.params)]
            return q.set_index("origin").sort_index()

        base = series(pick["persistence"])
        M = base[["target_date", "actual", "period"]].copy()
        for k, r in pick.items():
            M[k] = series(r)["pred"]
        sets = {"RLP": ["Ridge", "LightGBM", "persistence"],
                "all6": ["Ridge", "ElasticNet", "LightGBM", "RandomForest", "persistence", "SARIMAX"]}
        specs = [(s, rule, "tuned") for s in sets for rule in ("inverse_MAE", "top3", "median")
                 if not (rule == "top3" and s == "RLP")]
        specs.append(("RLP", "inverse_MAE", "reference"))
        for s, rule, setup in specs:
            mem = sets[s] if setup == "tuned" else ["Ridge_ref", "LightGBM_ref", "persistence"]
            e = M[["target_date", "actual", "period"]].copy()
            e["pred"] = ensemble_forecast(M, mem, rule)
            e = e.reset_index().rename(columns={"index": "origin"})
            e["h"], e["model"], e["features"], e["train_excl_covid"] = h, "Ensemble", "ensemble", False
            e["params"] = f"members={s};rule={rule};setup={setup}"
            out.append(e)
    return pd.concat([P] + out, ignore_index=True)


if __name__ == "__main__":
    df = load_v2()
    F, y_obs = build_features(df)
    jobs = []
    for h in HORIZONS:
        X = frame_for(F, y_obs, h, df)
        origins = X.index[(X["target_date"] >= VAL_START) & X["target"].notna()]
        for cand in candidates(fast=FAST):
            jobs.append((X, h, cand, origins))
    # slow jobs first for better load balancing
    jobs.sort(key=lambda j: {"LSTM": 0, "RandomForest": 1, "SARIMAX": 2, "ARIMA": 2}.get(j[2]["model"], 3))
    print(f"{len(jobs)} rolling-origin runs ...", flush=True)
    res = Parallel(n_jobs=-1, verbose=5)(delayed(one)(X, y_obs, h, c, o) for X, h, c, o in jobs)
    P = pd.concat(res, ignore_index=True)
    P["period"] = np.where(P["target_date"] >= TEST_START, "test", "validation")
    if not FAST:
        P = add_ensembles(P)
    P.to_csv(OUT / "predictions.csv", index=False)

    mval = metrics(P, "validation")
    mval.to_csv(OUT / "metrics_validation.csv", index=False)
    sel = select_on_validation(mval)          # <- validation metrics only
    sel.to_csv(OUT / "selection.csv", index=False)

    mtest_all = metrics(P, "test")
    mtest_all.to_csv(OUT / "metrics_test_all_candidates_EXPLORATORY.csv", index=False)
    chosen = sel[sel["role"].str.count(r"\|") == 0]
    mtest = mtest_all.merge(chosen[KEY + ["role"]], on=KEY, how="inner")
    base = mtest_all[mtest_all["model"].isin(BASELINES)].assign(role="baseline")
    mtest = pd.concat([mtest, base]).sort_values(["h", "role", "MAE_pp"])
    mtest = mtest.join(mval.set_index(KEY)["MAE_pp"].rename("val_MAE_pp"), on=KEY)
    mtest.to_csv(OUT / "metrics_test.csv", index=False)
    (OUT / "metrics.csv").unlink(missing_ok=True)

    pd.set_option("display.width", 250)
    print("\nSelected on validation:\n", sel[sel.role == "selected"].to_string(index=False))
    print("\nTest metrics (configurations chosen on validation or fixed in advance):\n",
          mtest[["h", "role", "model", "features", "params", "val_MAE_pp", "MAE_pp", "RMSE_pp",
                 "skill_MAE_vs_persistence"]].to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(11, 9), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        s = sel[(sel.h == h) & (sel.role == "selected")].iloc[0]
        q = P[(P.h == h) & (P.model == s.model) & (P.features == s.features) & (P.params == s.params)].sort_values("target_date")
        pe = P[(P.h == h) & (P.model == "persistence")].sort_values("target_date")
        ax.axvspan(VAL_START, TEST_START, color="#f2e6c9", alpha=.6, lw=0)
        ax.plot(q.target_date, 100 * q.actual, color="#222", lw=1.6, label="actual")
        ax.plot(q.target_date, 100 * q.pred, color="#1f77b4", lw=1.4, label=f"{s.model} (chosen on validation)")
        ax.plot(pe.target_date, 100 * pe.pred, color="#999", lw=1, ls="--", label="persistence")
        ax.set_ylabel("positivity (%)"); ax.set_title(f"h = {h} week(s) ahead  |  shaded = validation 2022-2023, then test")
        ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "forecasts.png", dpi=150)
