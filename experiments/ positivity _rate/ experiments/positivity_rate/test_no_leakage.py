"""Automatic leakage checks for the final pipeline. Run from the repo root:
    python -m pytest experiments/positivity_rate/test_no_leakage.py -q
(or plain `python experiments/positivity_rate/test_no_leakage.py`).

Each test targets one leakage route found in the v1 scripts."""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from config import CLIM_WINDOW, HORIZONS, TEST_START, VAL_START  # noqa: E402
from features import FEATURE_SETS, SEASONAL, build_features, frame_for, load_v2, train_rows  # noqa: E402

DF = load_v2()
ALL_FEATURES = sorted(set(sum(FEATURE_SETS.values(), [])))


def test_features_do_not_see_the_future():
    """v1: unshifted roll4 and bfill used future weeks. Scramble every value
    after a cut-off; features up to the cut-off must not change at all."""
    rng = np.random.default_rng(0)
    F0, _ = build_features(DF)
    for cut in DF.index[[60, 180, 300, 420]]:
        d = DF.copy()
        after = d.index > cut
        num = d.select_dtypes("number").columns
        d[num] = d[num].astype(float)
        d.loc[after, num] = rng.uniform(0, 1000, size=(after.sum(), len(num)))
        F1, _ = build_features(d)
        pd.testing.assert_frame_equal(F0.loc[:cut, ALL_FEATURES], F1.loc[:cut, ALL_FEATURES])


def test_target_week_values_are_not_features():
    """v1: positivity_rate(t) was a feature for INF_ALL(t). Changing only the
    target week t+h must leave the feature row at origin t unchanged."""
    F0, _ = build_features(DF)
    for h in HORIZONS:
        for i in (100, 250, 400):
            t, target_week = DF.index[i], DF.index[i + h]
            d = DF.copy()
            for c in ["INF_ALL", "INF_A", "INF_B", "INF_NEGATIVE", "SPEC_PROCESSED_NB", "positivity_rate", "share_A", "log_tests"]:
                d.loc[target_week, c] = d.loc[target_week, c] * 3 + 7
            F1, _ = build_features(d)
            pd.testing.assert_series_equal(F0.loc[t, ALL_FEATURES], F1.loc[t, ALL_FEATURES])


def test_training_fold_only_holds_observed_targets():
    """Rolling origin: no training row may have a target later than the origin."""
    F, y = build_features(DF)
    for h in HORIZONS:
        X = frame_for(F, y, h)
        for t in X.index[X["target_date"] >= VAL_START][::10]:
            tr = train_rows(X, t)
            assert tr["target_date"].max() <= t
            assert tr["target"].notna().all()


def test_seasonal_features_are_calendar_only():
    F, y = build_features(DF)
    X = frame_for(F, y, 4)
    d = DF.copy(); d.loc[:, "positivity_rate"] = 0.5
    F2, y2 = build_features(d)
    pd.testing.assert_frame_equal(X[SEASONAL], frame_for(F2, y2, 4)[SEASONAL])


def test_weather_climatology_precedes_validation_and_test():
    """Anomaly baselines must be computed from years before the validation
    (= calibration) period, not only before the test period."""
    assert all(end < VAL_START.year for _, end in CLIM_WINDOW.values())


def test_scrambling_validation_and_test_weather_leaves_climatology_unchanged():
    """Replace every weather value from the validation year (2022) on with noise:
    the climatology and every earlier anomaly must be bit-identical."""
    from weather import add_anomalies
    w = pd.read_csv(ROOT / "Data Set" / "saudi_weather_weekly.csv")
    w0, c0 = add_anomalies(w, CLIM_WINDOW)
    w2 = w.copy()
    late = w2["ISO_YEAR"] >= VAL_START.year
    rng = np.random.default_rng(1)
    w2.loc[late, "temperature_C"] = rng.uniform(-50, 80, late.sum())
    w2.loc[late, "humidity_%"] = rng.uniform(0, 100, late.sum())
    w1, c1 = add_anomalies(w2, CLIM_WINDOW)
    for src in c0:
        pd.testing.assert_frame_equal(c0[src], c1[src])
    pd.testing.assert_frame_equal(w0.loc[~late, ["temp_anom", "hum_anom"]], w1.loc[~late, ["temp_anom", "hum_anom"]])
    v2 = DF[["temp_anom", "hum_anom"]].dropna()            # the shipped dataset uses the same anomalies
    ref = w0.set_index(["ISO_YEAR", "ISO_WEEK"])[["temp_anom", "hum_anom"]]
    got = ref.reindex(pd.MultiIndex.from_arrays([DF.loc[v2.index, "ISO_YEAR"], DF.loc[v2.index, "ISO_WEEK"]]))
    np.testing.assert_allclose(got.to_numpy(), v2.to_numpy(), atol=1e-9)


def test_model_selection_sees_validation_metrics_only():
    """select_on_validation gets the validation table only; run_experiment.py
    must call it with mval, and the shipped selection.csv must equal the
    argmin of the shipped validation metrics."""
    from models import BASELINES, select_on_validation
    src = (HERE / "run_experiment.py").read_text()
    assert "select_on_validation(mval)" in src and "select_on_validation(mtest" not in src
    fake = pd.DataFrame({"h": [1, 1, 1], "model": ["Ridge", "HistGBM", "persistence"], "features": ["F1", "F1", "baseline"],
                         "train_excl_covid": [False] * 3, "params": ["alpha=1.0", "-", "-"], "MAE_pp": [2.0, 1.0, 0.5], "RMSE_pp": [1, 1, 1]})
    s = select_on_validation(fake)
    assert s[s.role == "selected"].model.item() == "HistGBM"      # baselines are not candidates
    mv, sel = HERE / "results" / "metrics_validation.csv", HERE / "results" / "selection.csv"
    if mv.exists() and sel.exists():
        m, sl = pd.read_csv(mv), pd.read_csv(sel)
        for h, g in m[~m.model.isin(BASELINES)].groupby("h"):
            best = g.sort_values(["MAE_pp", "RMSE_pp"]).iloc[0]
            chosen = sl[(sl.h == h) & (sl.role == "selected")].iloc[0]
            assert (best.model, best.features, str(best.params)) == (chosen.model, chosen.features, str(chosen.params))


def test_conformal_interval_uses_only_realised_residuals():
    """The interval at origin t may only use residuals whose target week <= t."""
    from analysis import rolling_conformal
    rng = np.random.default_rng(2)
    dates = pd.date_range("2023-01-02", periods=120, freq="7D")
    h = 4
    res = pd.DataFrame({"origin": dates - pd.Timedelta(weeks=h), "target_date": dates, "abs_res": rng.uniform(0, .1, 120)})
    origins = dates[60:100] - pd.Timedelta(weeks=h)
    _, q0 = rolling_conformal(res, origins, h, 0.8, 52, pd.Timestamp("2024-01-01"))
    for k, t in enumerate(origins[::7]):
        r2 = res.copy()
        r2.loc[r2.target_date > t, "abs_res"] = 99.0                  # poison the future
        _, q1 = rolling_conformal(r2, [t], h, 0.8, 52, pd.Timestamp("2024-01-01"))
        assert q1[0] == q0[list(origins).index(t)]


def test_missing_values_are_not_silently_zero():
    """v1 filled every blank INF_ALL with 0 and interpolated missing weeks."""
    status = DF["inf_all_status"]
    assert DF.loc[status.isin(["unknown", "missing_week"]), "positivity_rate"].isna().all()
    assert (DF.loc[status == "implied_zero", "INF_NEGATIVE"] == DF.loc[status == "implied_zero", "SPEC_PROCESSED_NB"]).all()
    assert (DF["inf_all_zero_inferred"] == (status == "implied_zero")).all()
    assert DF.loc[DF["inf_all_zero_inferred"] == 1, "INF_ALL_raw"].isna().all()   # original value preserved
    assert DF.loc[status == "reported", "INF_ALL_raw"].notna().all()
    assert len(pd.date_range(DF.index.min(), DF.index.max(), freq="7D")) == len(DF)  # no week dropped


def test_scalers_and_imputers_are_fitted_inside_the_fold():
    """v1: min-max over the full series. Every learned statistic must be fitted
    on the training fold of the current origin (tr = train_rows(...)) or on
    the history up to the origin (ARIMA), never at module level."""
    for f in ("run_experiment.py", "models.py"):
        src = (HERE / f).read_text()
        assert "bfill" not in src and "interpolate(" not in src and "MinMaxScaler" not in src and "fit_transform" not in src, f
        tree = ast.parse(src)
        top = " ".join(ast.unparse(n) for n in tree.body if isinstance(n, (ast.Assign, ast.Expr)))
        assert ".fit(" not in top, f
    for line in (HERE / "models.py").read_text().splitlines():
        if ".fit(" in line:
            assert "tr[" in line or "SARIMAX(hist" in line, line
    src = (HERE / "models.py").read_text()
    assert "self.mu = tr[" in src and "self.sd = tr[" in src   # LSTM normalisation from the fold


def test_anchor_and_weights_are_not_future_features():
    """delta targets add back the anchor (= y(t) or the 4-week mean up to t): it must be
    known at the origin. n_target (specimens of the target week) is a training weight
    only and must never be a model input."""
    F, y = build_features(DF)
    for h in HORIZONS:
        X = frame_for(F, y, h, DF)
        assert "n_target" not in ALL_FEATURES and "anchor" not in ALL_FEATURES
        pd.testing.assert_series_equal(X["anchor"], X["pos_lag0"].fillna(X["pos_roll4"]), check_names=False)
    src = (HERE / "models.py").read_text()
    assert 'tr["n_target"]' in src and 'X["n_target"]' not in src


def test_ensemble_weights_use_only_realised_member_errors():
    """Inverse-MAE / top-3 weights at origin t may only use member forecasts whose
    target week is <= t."""
    from models import ensemble_forecast
    rng = np.random.default_rng(3)
    idx = pd.date_range("2022-01-03", periods=80, freq="7D")
    h = 2
    M = pd.DataFrame({"target_date": idx + pd.Timedelta(weeks=h), "actual": rng.uniform(0, .3, 80),
                      "a": rng.uniform(0, .3, 80), "b": rng.uniform(0, .3, 80), "c": rng.uniform(0, .3, 80)}, index=idx)
    for rule in ("inverse_MAE", "top3", "median"):
        p0 = ensemble_forecast(M, ["a", "b", "c"], rule)
        for k in (20, 45, 70):
            t = idx[k]
            M2 = M.copy()
            M2.loc[M2.target_date > t, "actual"] = 99.0                # poison unrealised targets
            M2.loc[M2.index > t, ["a", "b", "c"]] = 0.0                  # and later forecasts
            assert np.isclose(ensemble_forecast(M2.loc[:t], ["a", "b", "c"], rule)[-1], p0[k])


def test_final_test_metrics_only_for_configurations_chosen_on_validation():
    """metrics_test.csv lists only roles fixed before looking at the test period."""
    mt = HERE / "results" / "metrics_test.csv"
    if mt.exists():
        roles = set(pd.read_csv(mt).role)
        assert all(r == "baseline" or r == "selected" or r.startswith(("best_", "reference_")) for r in roles)
        assert not any("|" in r for r in roles)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
