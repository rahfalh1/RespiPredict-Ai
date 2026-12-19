"""Statistical analysis of the final experiment. Run after run_experiment.py:
    python experiments/positivity_rate/analysis.py

Reads results/predictions.csv and results/selection.csv (configurations chosen
on validation) and writes, to results/:

    bootstrap_test.csv        moving-block bootstrap + Diebold-Mariano test of
                              MAE(model) - MAE(persistence) on the test period
    bootstrap_block_sensitivity.csv
    ablation.csv              F1 -> F2 -> F3 (weather) per family, val + test,
                              with a bootstrap CI for the weather increment
    peaks.csv                 peak timing / magnitude error per season
    lag_analysis.csv          lag (weeks) at which forecasts best match actuals
    conformal_coverage.csv    coverage + width of absolute and level-scaled conformal intervals
    intervals_test.csv        interval bounds for every test forecast (dashboard)
    feature_importance.csv    Ridge standardised coefficients, tree-model mean|SHAP|
    grouped_importance.csv    grouped permutation importance (test period)
    weather_diagnostics.csv   why weather adds little: correlations
    reporting_delay.json      end-of-series completeness check
    summary.json              headline numbers quoted in the report
    figures: intervals.png, peaks.png, ablation.png, importance_grouped.png, shap_h*.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (BOOTSTRAP_B, BOOTSTRAP_BLOCK, BOOTSTRAP_BLOCKS_SENS, HORIZONS, PI_LEVELS,  # noqa: E402
                    PI_ROLLING_WINDOW, PI_SCALE_FLOOR, SEED, TEST_START, VAL_START)
from features import FEATURE_SETS, SEASONAL, build_features, frame_for, load_v2, train_rows  # noqa: E402
from models import SKLEARN_FAMILIES, fit_sklearn, parse_params, predict_sklearn  # noqa: E402

TREES = ["RandomForest", "LightGBM", "HistGBM"]
SHORT = {"F1_positivity_lags": "F1", "F2_+composition_tests": "F2", "F3_+weather": "F3"}

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
KEY = ["h", "model", "features", "train_excl_covid", "params"]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ======================================================== helpers (pure, tested)
def moving_block_bootstrap_means(d, block, B, rng):
    """Bootstrap distribution of the mean of a serially dependent series d
    (Kunsch 1989): resample overlapping blocks of length `block`."""
    d = np.asarray(d, float)
    n = len(d)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    return d[idx].mean(axis=1)


def bootstrap_test(d, block, B, rng):
    """Mean loss differential with percentile CI and a two-sided p-value for
    H0: E[d] = 0 (bootstrap distribution re-centred on 0)."""
    d = np.asarray(d, float)
    bm = moving_block_bootstrap_means(d, block, B, rng)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p = float(np.mean(np.abs(bm - d.mean()) >= abs(d.mean())))
    return d.mean(), lo, hi, p


def diebold_mariano(d, h):
    """DM test with the Harvey-Leybourne-Newbold small-sample correction,
    HAC variance with h-1 autocovariances."""
    d = np.asarray(d, float)
    n, dbar = len(d), d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    dm = dbar / np.sqrt(var) if var > 0 else np.nan
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * corr
    return stat, 2 * stats.t.sf(abs(stat), df=n - 1)


def conformal_quantile(abs_res, level):
    """Split-conformal quantile: the ceil((n+1)*level)-th smallest |residual|."""
    r = np.sort(np.asarray(abs_res, float))
    n = len(r)
    k = int(np.ceil((n + 1) * level))
    return np.inf if k > n or n == 0 else r[k - 1]


def rolling_conformal(res, origins, h, level, window, static_calib_end, col="abs_res"):
    """For every forecast origin t, q_t is computed only from residuals whose
    TARGET week is <= t (already observed when forecasting from t).
    res: DataFrame[origin, target_date, <col>]. Returns (q_static, q_rolling).
    col = abs_res (absolute) or scaled_res (|error| / max(y(origin), floor))."""
    res = res.rename(columns={col: "abs_res"}).sort_values("target_date")
    calib = res[res["target_date"] < static_calib_end]["abs_res"]
    q_static = conformal_quantile(calib, level)
    q_roll = []
    for t in origins:
        known = res[res["target_date"] <= t]["abs_res"].iloc[-window:]
        q_roll.append(conformal_quantile(known, level))
    return q_static, np.array(q_roll)


# ======================================================== load
def get(P, h, model, features, excl, params):
    q = P[(P.h == h) & (P.model == model) & (P.features == features)
          & (P.train_excl_covid == excl) & (P.params == params)]
    return q.set_index("target_date").sort_index()


def label(r):
    if r["model"] in ("persistence", "seasonal_naive", "climatology", "ARIMA", "SARIMAX"):
        return r["model"]
    if r["model"] == "Ensemble":
        return f"Ensemble [{r['params']}]"
    return f"{r['model']} [{SHORT.get(r['features'], r['features'])}, {r['params']}]"


def main():
    rng = np.random.default_rng(SEED)
    P = pd.read_csv(OUT / "predictions.csv", parse_dates=["origin", "target_date"])
    P["params"] = P["params"].fillna("-")
    sel = pd.read_csv(OUT / "selection.csv")
    sel["params"] = sel["params"].fillna("-")
    summary = {"split": {"train": f"target < {VAL_START.date()}", "validation": f"{VAL_START.date()} .. {(TEST_START - pd.Timedelta(days=1)).date()}",
                         "test": f">= {TEST_START.date()} .. {P.target_date.max().date()}"}}

    def pers(h):
        return get(P, h, "persistence", "baseline", False, "-")

    # ---------------------------------------------------- 1. bootstrap + DM
    rows, sens = [], []
    main_roles = sel[(sel.role == "selected") | (sel.role.str.count(r"\|") == 0)]
    for _, r in main_roles.iterrows():
        h = r.h
        m, p = get(P, h, r.model, r.features, r.train_excl_covid, r.params), pers(h)
        for period in ("validation", "test"):
            mm, pp = m[m.period == period], p[p.period == period]
            j = mm.index.intersection(pp.index)
            d = 100 * ((mm.loc[j, "pred"] - mm.loc[j, "actual"]).abs() - (pp.loc[j, "pred"] - pp.loc[j, "actual"]).abs())
            mean, lo, hi, pval = bootstrap_test(d.values, BOOTSTRAP_BLOCK, BOOTSTRAP_B, rng)
            dm, dmp = diebold_mariano(d.values, h)
            mae_p = 100 * (pp.loc[j, "pred"] - pp.loc[j, "actual"]).abs().mean()
            rows.append({"h": h, "period": period, "role": r.role, "config": label(r), "n": len(j),
                         "MAE_model_pp": 100 * (mm.loc[j, "pred"] - mm.loc[j, "actual"]).abs().mean(),
                         "MAE_persistence_pp": mae_p, "diff_pp": mean, "diff_CI95_low": lo, "diff_CI95_high": hi,
                         "skill_pct": -100 * mean / mae_p, "skill_CI95_low_pct": -100 * hi / mae_p,
                         "skill_CI95_high_pct": -100 * lo / mae_p, "p_bootstrap": pval, "DM_stat": dm, "p_DM": dmp,
                         "significant_5pct": bool(hi < 0 or lo > 0)})
            if r.role == "selected" and period == "test":
                for L in BOOTSTRAP_BLOCKS_SENS:
                    mean, lo, hi, pval = bootstrap_test(d.values, L, BOOTSTRAP_B, rng)
                    sens.append({"h": h, "block_weeks": L, "diff_pp": mean, "CI95_low": lo, "CI95_high": hi, "p": pval})
    boot = pd.DataFrame(rows).round(4)
    boot.to_csv(OUT / "bootstrap_test.csv", index=False)
    pd.DataFrame(sens).round(4).to_csv(OUT / "bootstrap_block_sensitivity.csv", index=False)
    summary["bootstrap_selected_test"] = boot[(boot.role == "selected") & (boot.period == "test")][
        ["h", "config", "MAE_model_pp", "MAE_persistence_pp", "skill_pct", "diff_CI95_low", "diff_CI95_high", "p_bootstrap", "p_DM"]].to_dict("records")

    # ---------------------------------------------------- 2. ablation
    ab = []
    for h in HORIZONS:
        for fam in SKLEARN_FAMILIES:
            series = {}
            for fs in FEATURE_SETS:
                r = sel[(sel.h == h) & (sel.role == f"best_{fam}|{fs}")].iloc[0]
                s = get(P, h, fam, fs, r.train_excl_covid, r.params)
                series[fs] = s
                for period in ("validation", "test"):
                    q = s[s.period == period]
                    ab.append({"h": h, "family": fam, "features": fs, "period": period, "config": label(r),
                               "MAE_pp": 100 * (q.pred - q.actual).abs().mean()})
            a, b = series["F2_+composition_tests"], series["F3_+weather"]
            for period in ("validation", "test"):
                aa, bb = a[a.period == period], b[b.period == period]
                j = aa.index.intersection(bb.index)
                d = 100 * ((bb.loc[j, "pred"] - bb.loc[j, "actual"]).abs() - (aa.loc[j, "pred"] - aa.loc[j, "actual"]).abs())
                mean, lo, hi, pval = bootstrap_test(d.values, BOOTSTRAP_BLOCK, BOOTSTRAP_B, rng)
                ab.append({"h": h, "family": fam, "features": "weather increment (F3 - F2)", "period": period,
                           "MAE_pp": mean, "CI95_low": lo, "CI95_high": hi, "p_bootstrap": pval})
    ab = pd.DataFrame(ab).round(4)
    ab.to_csv(OUT / "ablation.csv", index=False)
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(13, 3.8), sharey=False)
    for ax, h in zip(axes, HORIZONS):
        q = ab[(ab.h == h) & (ab.period == "test") & ab.features.isin(FEATURE_SETS.keys())]
        piv = q.pivot(index="features", columns="family", values="MAE_pp").loc[list(FEATURE_SETS)]
        piv = piv[SKLEARN_FAMILIES]
        piv.plot.bar(ax=ax, rot=0, color=["#4c72b0", "#8172b3", "#55a868", "#dd8452", "#c44e52"], width=.8,
                     legend=(h == HORIZONS[0]))
        pm = 100 * (pers(h).query("period=='test'").eval("pred-actual").abs().mean())
        ax.axhline(pm, color="#444", ls="--", lw=1, label="persistence")
        ax.set_xticklabels(["F1 lags", "F2 +comp/tests", "F3 +weather"], fontsize=8)
        ax.set_title(f"h = {h}  (test MAE, pp)"); ax.set_xlabel(""); ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(min(piv.min().min(), pm) * 0.8, None)
    hs, ls = axes[0].get_legend_handles_labels()
    axes[0].get_legend().remove()
    fig.legend(hs, ls, loc="lower center", ncol=len(ls), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "ablation.png", dpi=150); plt.close(fig)

    # ---------------------------------------------------- 3. peaks + lag
    df = load_v2()
    F, y_obs = build_features(df)
    season = lambda d: d.year if d.month >= 7 else d.year - 1  # noqa: E731  July-June influenza season
    pk, lagrows = [], []
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(11, 8.5), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        r = sel[(sel.h == h) & (sel.role == "selected")].iloc[0]
        models = {"selected: " + label(r): get(P, h, r.model, r.features, r.train_excl_covid, r.params), "persistence": pers(h)}
        for fam in ("Ridge", "RandomForest", "LightGBM", "SARIMAX", "LSTM", "Ensemble"):
            rr = sel[(sel.h == h) & (sel.role == f"best_{fam}")]
            if len(rr) and rr.iloc[0].model != r.model:
                rr = rr.iloc[0]
                models[f"best {fam}: " + label(rr)] = get(P, h, rr.model, rr.features, rr.train_excl_covid, rr.params)
        for name, s in models.items():
            s = s.copy()
            s["season"] = [season(d) for d in s.index]
            for sea, g in s.groupby("season"):
                obs = y_obs[[season(d) == sea for d in y_obs.index]].dropna()
                apk = obs.idxmax()
                if apk < g.index.min() or apk > g.index.max() or len(g) < 26:
                    continue  # actual peak not inside the scored window
                ppk = g["pred"].idxmax()
                pk.append({"h": h, "model": name, "season": f"{sea}/{(sea + 1) % 100:02d}",
                           "period": g.loc[apk, "period"] if apk in g.index else "",
                           "actual_peak_week": apk.date(), "actual_peak_pp": 100 * obs.max(),
                           "pred_peak_week": ppk.date(), "pred_peak_pp": 100 * g["pred"].max(),
                           "peak_timing_error_weeks": int((ppk - apk).days // 7),
                           "peak_magnitude_error_pp": 100 * (g["pred"].max() - obs.max()),
                           "error_at_actual_peak_week_pp": 100 * (g.loc[apk, "pred"] - g.loc[apk, "actual"]) if apk in g.index else np.nan})
            t = s[s.period == "test"]
            cors = {k: t["pred"].corr(t["actual"].shift(k)) for k in range(0, 7)}
            lagrows.append({"h": h, "model": name, "best_lag_weeks": max(cors, key=cors.get),
                            **{f"corr_lag{k}": round(v, 3) for k, v in cors.items()}})
        sm = models["selected: " + label(r)]
        ax.plot(sm.index, 100 * sm.actual, color="#222", lw=1.6, label="actual")
        ax.plot(sm.index, 100 * sm.pred, color="#1f77b4", lw=1.3, label="selected model")
        ax.plot(models["persistence"].index, 100 * models["persistence"].pred, color="#999", ls="--", lw=1, label="persistence")
        for x in [p_ for p_ in pk if p_["h"] == h and p_["model"].startswith("selected")]:
            ax.axvline(pd.Timestamp(x["actual_peak_week"]), color="#c44e52", lw=.8)
            ax.axvline(pd.Timestamp(x["pred_peak_week"]), color="#1f77b4", lw=.8, ls=":")
        ax.axvspan(VAL_START, TEST_START, color="#f2e6c9", alpha=.6, lw=0)
        ax.set_title(f"h = {h}: actual peak (red) vs forecast peak (blue dotted)", fontsize=10)
        ax.set_ylabel("positivity (%)"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "peaks.png", dpi=150); plt.close(fig)
    pk = pd.DataFrame(pk).round(3)
    pk.to_csv(OUT / "peaks.csv", index=False)
    pd.DataFrame(lagrows).to_csv(OUT / "lag_analysis.csv", index=False)
    summary["peaks_selected"] = pk[pk.model.str.startswith(("selected", "persistence"))].astype(str).to_dict("records")

    # ---------------------------------------------------- 4. conformal intervals
    cov, ints = [], []
    for h in HORIZONS:
        X = frame_for(F, y_obs, h)
        r = sel[(sel.h == h) & (sel.role == "selected")].iloc[0]
        rref = sel[(sel.h == h) & (sel.role == "reference_Ridge")].iloc[0]
        for name, rr in (("selected", r), ("reference Ridge", rref), ("persistence", None)):
            s = pers(h) if rr is None else get(P, h, rr.model, rr.features, rr.train_excl_covid, rr.params)
            res = s.reset_index()[["origin", "target_date", "actual", "pred", "period"]]
            res["abs_res"] = (res.actual - res.pred).abs()
            res["scale"] = X.loc[res.origin, "anchor"].clip(lower=PI_SCALE_FLOOR).fillna(PI_SCALE_FLOOR).to_numpy()
            res["scaled_res"] = res.abs_res / res.scale
            test = res[res.period == "test"].reset_index(drop=True)
            rec = test[["origin", "target_date", "actual", "pred"]].copy()
            for lvl in PI_LEVELS:
                for method, col in (("absolute", "abs_res"), ("level-scaled", "scaled_res")):
                    q_s, q_r = rolling_conformal(res[["origin", "target_date", col]], test.origin, h, lvl,
                                                 PI_ROLLING_WINDOW, TEST_START, col=col)
                    mult = test.scale.to_numpy() if method == "level-scaled" else 1.0
                    for kind, q in (("static (validation 2022-23)", np.full(len(test), q_s)),
                                    (f"rolling (last {PI_ROLLING_WINDOW} realised)", q_r)):
                        half = q * mult
                        lo, hi = (test.pred - half).clip(0, 1), (test.pred + half).clip(0, 1)
                        inside = (test.actual >= lo) & (test.actual <= hi)
                        peakw = test.actual >= test.actual.quantile(0.75)
                        cov.append({"h": h, "which": name, "model": label(rr) if rr is not None else "persistence",
                                    "method": method, "calibration": kind, "nominal": lvl, "coverage": inside.mean(),
                                    "coverage_top25pct_weeks": inside[peakw].mean(),
                                    "coverage_other_weeks": inside[~peakw].mean(),
                                    "mean_width_pp": 100 * (hi - lo).mean(), "n": len(test)})
                        if name == "selected" and kind.startswith("rolling"):
                            pre = "" if method == "level-scaled" else "abs_"
                            rec[f"{pre}lo{int(lvl * 100)}"], rec[f"{pre}hi{int(lvl * 100)}"] = lo.values, hi.values
            if name == "selected":
                rec["h"], rec["model"] = h, label(r)
                ints.append(rec)
    cov = pd.DataFrame(cov).round(3)
    cov.to_csv(OUT / "conformal_coverage.csv", index=False)
    ints = pd.concat(ints)
    ints.to_csv(OUT / "intervals_test.csv", index=False)
    summary["conformal_selected"] = cov[(cov.which == "selected") & cov.calibration.str.startswith("rolling")].to_dict("records")
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(11, 8.5), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        q = ints[ints.h == h]
        ax.fill_between(q.target_date, 100 * q.lo95, 100 * q.hi95, color="#1f77b4", alpha=.15, lw=0, label="95% PI")
        ax.fill_between(q.target_date, 100 * q.lo80, 100 * q.hi80, color="#1f77b4", alpha=.3, lw=0, label="80% PI")
        ax.plot(q.target_date, 100 * q.actual, color="#222", lw=1.5, label="actual")
        ax.plot(q.target_date, 100 * q.pred, color="#1f77b4", lw=1.2, label="forecast")
        ax.set_title(f"h = {h}: {q.model.iloc[0]}, level-scaled rolling conformal intervals (test)", fontsize=10)
        ax.set_ylabel("positivity (%)"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, ncol=4)
    fig.tight_layout(); fig.savefig(OUT / "intervals.png", dpi=150); plt.close(fig)

    # ---------------------------------------------------- 5. feature importance
    import shap
    groups = {"positivity lags": ["pos_lag0", "pos_lag1", "pos_lag2", "pos_lag3", "pos_roll4", "pos_diff1", "obs_missing"],
              "A/B composition": ["share_A_lag0", "share_A_roll4"], "testing volume": ["log_tests_lag0", "tests_growth"],
              "weather": ["temp_anom", "hum_anom", "temp_anom_roll4", "hum_anom_roll4"],
              "seasonality": SEASONAL, "COVID flag": ["covid"]}
    fi, gi = [], []
    cols = FEATURE_SETS["F3_+weather"] + SEASONAL
    mval = pd.read_csv(OUT / "metrics_validation.csv")
    for h in HORIZONS:
        X = frame_for(F, y_obs, h, df)
        t0 = X.index[X.target_date < TEST_START].max()
        test_rows = X[(X.target_date >= TEST_START) & X.target.notna()]
        g = mval[(mval.h == h) & mval.model.isin(TREES)].sort_values("MAE_pp")
        tree = g.iloc[0].model                       # best tree family on validation
        for fam in ("Ridge", tree):
            r = sel[(sel.h == h) & (sel.role == f"best_{fam}|F3_+weather")].iloc[0]
            prm = parse_params(r.params)
            tr = train_rows(X, t0)                   # model as it stood at the start of the test period
            mdl = fit_sklearn(fam, tr, cols, prm.get("target", "level"), bool(prm.get("weighted", 0)))
            tag = f"{fam} (F3, {r.params})"
            if fam == "Ridge":
                names = mdl[:-1].get_feature_names_out(cols)
                for n_, c in zip(names, mdl[-1].coef_):
                    fi.append({"h": h, "model": tag, "feature": n_, "importance": c, "kind": "standardised coefficient"})
            else:
                est = mdl[-1] if hasattr(mdl, "steps") else mdl
                Z = mdl[:-1].transform(test_rows[cols]) if hasattr(mdl, "steps") else test_rows[cols]
                zn = mdl[:-1].get_feature_names_out(cols) if hasattr(mdl, "steps") else np.array(cols)
                sv = np.asarray(shap.TreeExplainer(est).shap_values(Z))
                for n_, v in zip(zn, np.abs(sv).mean(0)):
                    fi.append({"h": h, "model": tag, "feature": n_, "importance": 100 * v,
                               "kind": "mean |SHAP| (pp), test rows"})
                keep = [i for i, n_ in enumerate(zn) if not str(n_).startswith("missingindicator")]
                plt.figure()
                shap.summary_plot(sv[:, keep] * 100, pd.DataFrame(np.asarray(Z)[:, keep], columns=zn[keep]),
                                  show=False, max_display=14)
                what = "change y(t+h)-y(t)" if prm.get("target") == "delta" else "level"
                plt.title(f"{fam} (F3) SHAP values, h = {h} (pp, target = {what})", fontsize=10)
                plt.tight_layout(); plt.savefig(OUT / f"shap_h{h}.png", dpi=130); plt.close("all")
            tg = prm.get("target", "level")
            base = np.abs(predict_sklearn(mdl, test_rows, cols, tg) - test_rows.target).mean()
            for gname, gcols in groups.items():
                inc = []
                for _ in range(50):
                    Zp = test_rows.copy()
                    perm = rng.permutation(len(Zp))
                    Zp[gcols] = Zp[gcols].to_numpy()[perm]
                    inc.append(np.abs(predict_sklearn(mdl, Zp, cols, tg) - test_rows.target).mean() - base)
                gi.append({"h": h, "model": fam, "config": tag, "group": gname, "MAE_increase_pp": 100 * np.mean(inc),
                           "sd_pp": 100 * np.std(inc)})
    fi = pd.DataFrame(fi).round(5)
    fi.to_csv(OUT / "feature_importance.csv", index=False)
    gi = pd.DataFrame(gi).round(4)
    gi.to_csv(OUT / "grouped_importance.csv", index=False)
    fams = list(dict.fromkeys(gi.model))
    fig, axes = plt.subplots(1, len(fams), figsize=(5 * len(fams), 3.8), sharey=True)
    for ax, fam in zip(np.atleast_1d(axes), fams):
        piv = gi[gi.model == fam].pivot(index="group", columns="h", values="MAE_increase_pp").loc[list(groups)]
        piv.plot.barh(ax=ax, color=["#4c72b0", "#55a868", "#c44e52"][:piv.shape[1]], width=.75)
        ax.set_title(f"{fam} (F3): MAE increase when permuted (pp)", fontsize=10)
        ax.axvline(0, color="#444", lw=.8); ax.invert_yaxis(); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(title="h", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "importance_grouped.png", dpi=150); plt.close(fig)
    summary["grouped_importance"] = gi.to_dict("records")

    # ---------------------------------------------------- 6. weather diagnostics
    wd = []
    for h in HORIZONS:
        X = frame_for(F, y_obs, h, df)
        X["delta"] = X.target - X.pos_lag0
        X["temperature_C"], X["humidity"] = df["temperature_C"], df["humidity_%"]
        rr = sel[(sel.h == h) & (sel.role == "best_Ridge|F2_+composition_tests")].iloc[0]
        s = get(P, h, "Ridge", "F2_+composition_tests", rr.train_excl_covid, rr.params)
        resid = (s.actual - s.pred)
        resid.index = s.origin.values
        X["resid_F2"] = resid
        for period, msk in (("train (<2022)", X.target_date < VAL_START), ("val+test (2022+)", X.target_date >= VAL_START)):
            q = X[msk & X.target.notna()]
            for v in ("temperature_C", "humidity", "temp_anom", "hum_anom", "temp_anom_roll4", "hum_anom_roll4"):
                wd.append({"h": h, "period": period, "variable": v,
                           "corr_with_target_level": q[v].corr(q.target),
                           "corr_with_change_y(t+h)-y(t)": q[v].corr(q.delta),
                           "corr_with_F2_Ridge_residual": q[v].corr(q.resid_F2) if q.resid_F2.notna().sum() > 10 else np.nan,
                           "n": len(q)})
    wd = pd.DataFrame(wd).round(3)
    wd.to_csv(OUT / "weather_diagnostics.csv", index=False)
    wsrc = df.groupby("weather_source")[["temp_anom", "hum_anom"]].agg(["mean", "std"]).round(3)
    summary["weather_anomaly_by_source"] = {src: {f"{a}_{b}": float(v) for (a, b), v in row.items()}
                                            for src, row in wsrc.iterrows()}

    # ---------------------------------------------------- 7. reporting delay check
    tail = df[["SPEC_PROCESSED_NB", "INF_ALL"]].tail(8).copy()
    prev = df[["SPEC_PROCESSED_NB"]].shift(52).tail(8)
    rd = {"last_week_in_data": str(df.index.max().date()),
          "last8_specimens": tail.SPEC_PROCESSED_NB.astype(int).tolist(),
          "same_weeks_previous_year": prev.SPEC_PROCESSED_NB.fillna(-1).astype(int).tolist(),
          "median_specimens_2025": float(df.loc["2025", "SPEC_PROCESSED_NB"].median()),
          "note": "Snapshot of FluNet downloaded once; values are as finally reported (no vintages). "
                  "A drop in the last weeks relative to the same weeks a year before would indicate incomplete, "
                  "still-backfilling reports."}
    rd["last8_ratio_to_previous_year"] = (tail.SPEC_PROCESSED_NB / prev.SPEC_PROCESSED_NB).round(2).tolist()
    (OUT / "reporting_delay.json").write_text(json.dumps(rd, indent=2))
    summary["reporting_delay"] = rd

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    pd.set_option("display.width", 250)
    print(boot[boot.period == "test"][["h", "role", "config", "MAE_model_pp", "MAE_persistence_pp", "skill_pct",
                                        "diff_CI95_low", "diff_CI95_high", "p_bootstrap", "p_DM"]].to_string(index=False))
    print(ab[ab.features.str.startswith("weather")].to_string(index=False))
    print(pk.to_string(index=False))
    print(cov[cov.calibration.str.startswith("rolling")].to_string(index=False))
    print(gi.to_string(index=False))


if __name__ == "__main__":
    main()
