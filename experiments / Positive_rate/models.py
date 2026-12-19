"""Model zoo and rolling-origin runner for the final positivity-rate pipeline.

Families (all forecast positivity_rate(t+h) at the end of week t):
    baselines   persistence, seasonal_naive, climatology
    statistical ARIMA(2,0,1)+c, SARIMAX = ARIMA + 2 Fourier week-of-year pairs
    ML          Ridge, ElasticNet, LightGBM, RandomForest, HistGBM, each with 12
                setups: feature set F1/F2/F3 x target level/delta x weights off/on
    deep        LSTM (F2, 8-week window, 16 or 32 hidden units)
    Ensemble    built in run_experiment.py from the members' forecasts

Every statistic (imputation, scaling, weights of the ensemble) is fitted on
rows whose target week is <= the forecast origin (features.train_rows).
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (ENSEMBLE_MIN, ENSEMBLE_WINDOW, LSTM_HIDDEN, REFIT_EVERY, SETUP_FEATURES, SETUP_TARGETS,
                    SETUP_WEIGHTS, WEIGHT_CAP)
from features import FEATURE_SETS, SEASONAL, train_rows

FS = {"F1": "F1_positivity_lags", "F2": "F2_+composition_tests", "F3": "F3_+weather"}
SKLEARN_FAMILIES = ["Ridge", "ElasticNet", "LightGBM", "RandomForest", "HistGBM"]
STEP = {"Ridge": "ridge", "ElasticNet": "elasticnet", "RandomForest": "randomforestregressor"}


def _linear(est):
    return make_pipeline(SimpleImputer(strategy="mean", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), est)


def make_sklearn(name, params=None):
    if name == "Ridge":
        return _linear(Ridge(alpha=1.0))
    if name == "ElasticNet":
        return _linear(ElasticNet(alpha=0.0005, l1_ratio=0.5, max_iter=20000))
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, max_depth=3, min_child_samples=10,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                             random_state=42, verbose=-1, n_jobs=1)
    if name == "RandomForest":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                             RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3,
                                                   max_features=0.5, random_state=42, n_jobs=1))
    if name == "HistGBM":
        return HistGradientBoostingRegressor(max_iter=300, max_depth=3, learning_rate=0.05, min_samples_leaf=10,
                                             l2_regularization=1.0, random_state=42)
    raise ValueError(name)


def fit_sklearn(name, tr, cols, target="level", weighted=False):
    """Fit one sklearn-family model on training rows tr (target week <= origin)."""
    yy = tr["target"] - tr["anchor"] if target == "delta" else tr["target"]
    keep = yy.notna()
    tr, yy = tr[keep], yy[keep]
    kw = {}
    if weighted:
        w = (tr["n_target"].clip(upper=WEIGHT_CAP) / WEIGHT_CAP).fillna(0).to_numpy()
        kw = {f"{STEP[name]}__sample_weight": w} if name in STEP else {"sample_weight": w}
    return make_sklearn(name).fit(tr[cols], yy, **kw)


def predict_sklearn(mdl, X, cols, target="level"):
    p = mdl.predict(X[cols])
    return p + X["anchor"].to_numpy() if target == "delta" else p


# ---------------------------------------------------------------- ARIMA / SARIMAX
class ArimaForecaster:
    """ARIMA(2,0,1)+const on the positivity series (in %), optionally with K pairs of
    Fourier week-of-year terms as exogenous input (SARIMAX; the calendar is known in
    advance). Missing weeks are handled by the Kalman filter, no imputation.
    Parameters are refitted on data <= t every REFIT origins; in between, the fitted
    parameters are re-filtered on data <= origin."""
    REFIT = 13

    def __init__(self, y_obs, K=0):
        self.y_obs, self.K, self.res, self.n = y_obs, K, None, 0

    def _exog(self, idx):
        if not self.K:
            return None
        woy = pd.Index(idx).isocalendar().week.to_numpy()
        return pd.DataFrame({f"{f}{k}": fn(2 * np.pi * k * woy / 52.18) for k in range(1, self.K + 1)
                             for f, fn in (("sin", np.sin), ("cos", np.cos))}, index=idx)

    def predict(self, t, h):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        hist = (100 * self.y_obs[self.y_obs.index <= t]).asfreq("7D")
        ex = self._exog(hist.index)
        if self.res is None or self.n % self.REFIT == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.res = SARIMAX(hist, exog=ex, order=(2, 0, 1), trend="c").fit(disp=False)
            cur = self.res
        else:
            cur = self.res.apply(hist, exog=ex)
        self.n += 1
        fut = pd.date_range(hist.index[-1] + pd.Timedelta(weeks=1), periods=h, freq="7D")
        return float(cur.forecast(h, exog=self._exog(fut)).iloc[-1]) / 100


# ---------------------------------------------------------------- LSTM
class LstmForecaster:
    """Architecture (as implemented):
        input   : window of the last WINDOW=8 weeks x k features (F2 set + 2 seasonal = 14)
        layer 1 : LSTM, 1 layer, `hidden` units (16 or 32, chosen on validation)
        layer 2 : Dropout(p=0.2) on the last hidden state
        output  : Linear(hidden -> 1) = positivity_rate(t+h) (x10 internally)
    Adam (lr 3e-3), MSE loss, full-batch, max 300 epochs, early stopping with
    patience 30 on the last 15% of the training fold (by target date), gradient
    clipping 1.0, ensemble mean over 3 seeds, refit every 13 origins.
    Normalisation stats come from the training fold only; NaN -> 0 after
    standardising (= fold mean), the obs_missing flag tells the model."""
    WINDOW, EPOCHS, PATIENCE, LR, SEEDS, REFIT = 8, 300, 30, 3e-3, (0, 1, 2), 13

    def __init__(self, X, cols, hidden=32):
        self.X, self.cols, self.hidden, self.models, self.n = X, cols, hidden, None, 0
        self.pos = {d: i for i, d in enumerate(X.index)}

    def _windows(self, M, origins):
        idx = np.array([self.pos[o] for o in origins])
        return np.stack([M[i - self.WINDOW + 1:i + 1] for i in idx]).astype(np.float32)

    def _fit(self, t):
        import torch
        import torch.nn as nn
        torch.set_num_threads(2)
        tr = train_rows(self.X, t)
        tr = tr[[self.pos[o] >= self.WINDOW - 1 for o in tr.index]]
        self.mu = tr[self.cols].mean()
        self.sd = tr[self.cols].std().replace(0, 1).fillna(1)
        self.M = ((self.X[self.cols] - self.mu) / self.sd).fillna(0).to_numpy()
        Xw = torch.tensor(self._windows(self.M, tr.index))
        yw = torch.tensor(10 * tr["target"].to_numpy(dtype=np.float32)).unsqueeze(1)
        n_val = max(1, int(0.15 * len(tr)))
        Xt, yt, Xv, yv = Xw[:-n_val], yw[:-n_val], Xw[-n_val:], yw[-n_val:]

        class Net(nn.Module):
            def __init__(s, k, hdim):
                super().__init__()
                s.lstm, s.drop, s.fc = nn.LSTM(k, hdim, batch_first=True), nn.Dropout(0.2), nn.Linear(hdim, 1)

            def forward(s, x):
                return s.fc(s.drop(s.lstm(x)[1][0][-1]))

        self.models = []
        for seed in self.SEEDS:
            torch.manual_seed(seed)
            net = Net(len(self.cols), self.hidden)
            opt = torch.optim.Adam(net.parameters(), lr=self.LR)
            best, best_state, wait = np.inf, None, self.PATIENCE
            for _ in range(self.EPOCHS):
                net.train(); opt.zero_grad()
                loss = nn.functional.mse_loss(net(Xt), yt)
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                net.eval()
                with torch.no_grad():
                    v = nn.functional.mse_loss(net(Xv), yv).item()
                if v < best:
                    best, best_state, wait = v, {k: p.clone() for k, p in net.state_dict().items()}, self.PATIENCE
                else:
                    wait -= 1
                    if wait == 0:
                        break
            net.load_state_dict(best_state); net.eval()
            self.models.append(net)

    def predict(self, t, h):
        import torch
        if self.models is None or self.n % self.REFIT == 0:
            self._fit(t)
        self.n += 1
        x = torch.tensor(self._windows(self.M, [t]))
        with torch.no_grad():
            return float(np.mean([m(x).item() for m in self.models])) / 10


# ---------------------------------------------------------------- runner
def run_config(X, y_obs, h, cand, origins, require_actual=True):
    """Rolling-origin forecasts of one candidate over `origins` (chronological).
    cand: dict(model, features, cols, excl_covid, params). X must contain the
    columns anchor (persistence forecast) and n_target (training weight only)."""
    mname, cols, excl, params = cand["model"], cand["cols"], cand["excl_covid"], cand["params"]
    stateful = (ArimaForecaster(y_obs, K=0) if mname == "ARIMA"
                else ArimaForecaster(y_obs, K=2) if mname == "SARIMAX"
                else LstmForecaster(X, cols + SEASONAL, hidden=params["hidden"]) if mname == "LSTM" else None)
    target, weighted = params.get("target", "level"), bool(params.get("weighted", 0))
    out, fitted = [], None
    for i, t in enumerate(origins):
        xt = X.loc[t]
        if mname == "persistence":
            p = xt["anchor"]
        elif mname == "seasonal_naive":
            p = y_obs.get(xt["target_date"] - pd.Timedelta(weeks=52), np.nan)
        elif mname == "climatology":
            hist = y_obs[y_obs.index <= t].dropna()
            p = hist[hist.index.isocalendar().week == xt["target_date"].isocalendar()[1]].mean()
        elif stateful is not None:
            p = stateful.predict(t, h)
        else:
            if fitted is None or i % REFIT_EVERY == 0:
                tr = train_rows(X, t, exclude_covid=excl)
                fitted = fit_sklearn(mname, tr, cols + SEASONAL, target, weighted)
            p = float(predict_sklearn(fitted, X.loc[[t]], cols + SEASONAL, target)[0])
        out.append((t, xt["target_date"], xt["target"], p))
    o = pd.DataFrame(out, columns=["origin", "target_date", "actual", "pred"])
    o = o.dropna() if require_actual else o.dropna(subset=["pred"])
    o["pred"] = o["pred"].clip(0, 1)
    return o


def params_str(params):
    return ";".join(f"{k}={v}" for k, v in sorted(params.items())) if params else "-"


def parse_params(p):
    if p == "-" or pd.isna(p):
        return {}
    out = {}
    for kv in str(p).split(";"):
        k, v = kv.split("=")
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


REFERENCE = dict(features="F2_+composition_tests", target="level", weighted=0)   # fixed settings chosen in advance


def candidates(fast=False):
    for b in ("persistence", "seasonal_naive", "climatology"):
        yield dict(model=b, features="baseline", cols=None, excl_covid=False, params={})
    for s in ("ARIMA", "SARIMAX"):
        yield dict(model=s, features="target_only", cols=None, excl_covid=False, params={})
    for fam in SKLEARN_FAMILIES:
        for f in SETUP_FEATURES:
            for tg in SETUP_TARGETS:
                for w in SETUP_WEIGHTS:
                    yield dict(model=fam, features=FS[f], cols=FEATURE_SETS[FS[f]], excl_covid=False,
                               params={"target": tg, "weighted": int(w)})
    if not fast:
        for hd in LSTM_HIDDEN:
            yield dict(model="LSTM", features=FS["F2"], cols=FEATURE_SETS[FS["F2"]], excl_covid=False,
                       params={"hidden": hd})


def ensemble_forecast(M, members, rule):
    """M: DataFrame indexed by origin with target_date, actual and one column per member,
    chronological. Weights at origin t use only member forecasts whose target week <= t."""
    out = []
    for t in M.index:
        cur = M.loc[t, members].to_numpy(dtype=float)
        if rule == "median":
            out.append(float(np.median(cur)))
            continue
        seen = M[M["target_date"] <= t].tail(ENSEMBLE_WINDOW)
        if len(seen) < ENSEMBLE_MIN:
            out.append(float(cur.mean()))
            continue
        err = seen[members].sub(seen["actual"], axis=0).abs().mean().to_numpy()
        if rule == "top3":
            out.append(float(cur[np.argsort(err)[:3]].mean()))
        else:  # inverse trailing MAE
            w = 1 / (err + 1e-4)
            out.append(float(np.dot(w / w.sum(), cur)))
    return np.clip(out, 0, 1)


def score(o):
    err = o["pred"] - o["actual"]
    peak = o["actual"] >= o["actual"].quantile(0.75)
    return {"n": len(o), "MAE_pp": 100 * err.abs().mean(), "RMSE_pp": 100 * np.sqrt((err ** 2).mean()),
            "MAE_top25pct_weeks_pp": 100 * err[peak].abs().mean()}


BASELINES = {"persistence", "seasonal_naive", "climatology"}
KEYCOLS = ["h", "model", "features", "train_excl_covid", "params"]


def select_on_validation(mval):
    """Model selection uses ONLY validation-period metrics (mval). Per horizon:
    'selected' = lowest validation MAE over every learned candidate (all families,
    setups and ensembles); 'best_<family>' = lowest validation MAE inside a family;
    'best_<family>|<feature set>' = the same inside one feature set (ablation);
    'reference_<family>' = the fixed setup chosen in advance (F2, level, unweighted).
    Nothing from the test period is an input to this function."""
    learned = mval[~mval["model"].isin(BASELINES)]
    rows = []
    for h, g in learned.groupby("h"):
        g = g.sort_values(["MAE_pp", "RMSE_pp"])
        rows.append({**g.iloc[0][KEYCOLS].to_dict(), "role": "selected"})
        for fam, gf in g.groupby("model"):
            rows.append({**gf.iloc[0][KEYCOLS].to_dict(), "role": f"best_{fam}"})
        for (fam, fs), gf in g.groupby(["model", "features"]):
            rows.append({**gf.iloc[0][KEYCOLS].to_dict(), "role": f"best_{fam}|{fs}"})
        ref = params_str({"target": REFERENCE["target"], "weighted": REFERENCE["weighted"]})
        for fam in SKLEARN_FAMILIES:
            q = g[(g.model == fam) & (g.features == REFERENCE["features"]) & (g.params == ref)]
            if len(q):
                rows.append({**q.iloc[0][KEYCOLS].to_dict(), "role": f"reference_{fam}"})
        for fam, prm in (("ARIMA", "-"), ("SARIMAX", "-"), ("LSTM", "hidden=32"), ("Ensemble", "members=RLP;rule=inverse_MAE;setup=reference")):
            q = g[(g.model == fam) & (g.params == prm)]
            if len(q):
                rows.append({**q.iloc[0][KEYCOLS].to_dict(), "role": f"reference_{fam}"})
    return pd.DataFrame(rows)


ENSEMBLE_SETS = {"RLP": ["Ridge", "LightGBM", "persistence"],
                 "all6": ["Ridge", "ElasticNet", "LightGBM", "RandomForest", "persistence", "SARIMAX"]}


def ensemble_members(sel, h, params):
    """Member configurations (rows of selection.csv / baseline dicts) of an Ensemble
    candidate, as add_ensembles() in run_experiment.py builds them."""
    p = parse_params(params)
    names = ENSEMBLE_SETS[p["members"]]
    out = {}
    for m in names:
        if m == "persistence":
            out[m] = dict(h=h, model="persistence", features="baseline", train_excl_covid=False, params="-")
        elif m == "SARIMAX":
            out[m] = dict(h=h, model="SARIMAX", features="target_only", train_excl_covid=False, params="-")
        else:
            role = f"reference_{m}" if p["setup"] == "reference" else f"best_{m}"
            out[m] = sel[(sel.h == h) & (sel.role == role)].iloc[0].to_dict()
    return out, p["rule"]


def cand_from_row(r):
    feats = r["features"]
    return dict(model=r["model"], features=feats, cols=FEATURE_SETS.get(feats),
                excl_covid=bool(r["train_excl_covid"]), params=parse_params(r["params"]))


def run_any(X, y_obs, h, r, origins, sel, require_actual=True):
    """run_config for any row of selection.csv, Ensemble included (members are
    re-run over the same origins and combined with the same rule)."""
    if r["model"] != "Ensemble":
        return run_config(X, y_obs, h, cand_from_row(r), origins, require_actual)
    members, rule = ensemble_members(sel, h, r["params"])
    M = None
    for k, mr in members.items():
        o = run_config(X, y_obs, h, cand_from_row(mr), origins, require_actual=False).set_index("origin")
        if M is None:
            M = X.loc[origins, ["target_date", "target"]].rename(columns={"target": "actual"})
        M[k] = o["pred"]
    M = M.dropna(subset=list(members))
    o = M[["target_date", "actual"]].copy()
    o["pred"] = ensemble_forecast(M, list(members), rule)
    o = o.reset_index().rename(columns={"index": "origin"})
    return o.dropna() if require_actual else o
