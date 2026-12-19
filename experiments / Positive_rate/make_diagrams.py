"""Figures for the report (Chapters 2, 3 and 5). Run after run_experiment.py:
    python experiments/positivity_rate/make_diagrams.py
Writes to experiments/positivity_rate/figures/:
    fig_split_timeline.png       train / validation / test periods (Ch. 3)
    fig_system_architecture.png  end-to-end system, data -> dashboard (Ch. 5)
    fig_framework.png            replacement for Figure 2.3 (Ch. 2)
    fig_lstm_architecture.png    the LSTM as implemented (Ch. 5)
    fig_preprocessing.png        preprocessing pipeline (Ch. 3, Figure 3.2)
    fig_target_features.png      target, predictors and baselines (Ch. 3, Figure 3.3)
    fig_models.png               candidate models and selection (Ch. 3, Figure 3.4)
    fig_implementation.png       software modules and data flow (Ch. 5)
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import CLIM_WINDOW, COVID, TEST_START, VAL_START  # noqa: E402
from features import FEATURE_SETS, SEASONAL, load_v2  # noqa: E402

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
C = {"data": "#dbe9f6", "proc": "#e2f0d9", "model": "#fde9d9", "eval": "#ede1f5", "out": "#fff2cc", "edge": "#4a4a4a"}


def box(ax, x, y, w, h, text, color, fs=9, bold_first=True, lh=0.035):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                                fc=color, ec=C["edge"], lw=1))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h - 0.022, lines[0], ha="center", va="top", fontsize=fs, weight="bold")
        ax.text(x + w / 2, y + h - 0.022 - lh, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs - 1.5, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p, q, style="-|>", color=C["edge"], ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, lw=1.2, ls=ls))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


# ------------------------------------------------------------------ split timeline
def split_timeline():
    df = load_v2()
    y = 100 * df["positivity_rate"].where(df["target_valid"] == 1)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 4.6), height_ratios=[3, 1.2], sharex=True)
    end = df.index.max()
    spans = [(df.index.min(), VAL_START, "#4c72b0", "Training (2017-01 to 2021-12)"),
             (VAL_START, TEST_START, "#dd8452", "Validation\n(2022-2023)"),
             (TEST_START, end, "#55a868", f"Test ({TEST_START:%Y-%m} to {end:%Y-%m})")]
    for a, b, c, lab in spans:
        ax.axvspan(a, b, color=c, alpha=.13, lw=0)
    ax.axvspan(*COVID, color="#999", alpha=.18, lw=0, hatch="//")
    ax.plot(y.index, y, color="#222", lw=1.1)
    ax.text(COVID[0] + (COVID[1] - COVID[0]) / 2, ax.get_ylim()[1] * .92, "COVID-19 period\n(covid flag\nas a feature)",
            ha="center", va="top", fontsize=8, color="#444")
    ax.set_ylabel("Influenza positivity (%)"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Chronological split by target week (no shuffling); rolling-origin refits inside validation and test", fontsize=10)
    for i, (a, b, c, lab) in enumerate(spans):
        ax2.barh(0, (b - a).days, left=a, color=c, height=.5)
        ax2.text(a + (b - a) / 2, 0, lab, ha="center", va="center", fontsize=8 if "\n" in lab else 8.5, color="white", weight="bold")
    ax2.text(df.index.min(), -.75, "Selection of model family, feature set, target form, weighting and ensemble uses validation MAE only. "
             f"Weather climatology: NOAA {CLIM_WINDOW['noaa'][0]}-{CLIM_WINDOW['noaa'][1]}, "
             f"Open-Meteo {CLIM_WINDOW['open-meteo'][0]}-{CLIM_WINDOW['open-meteo'][1]} (both before validation).",
             fontsize=7.5, color="#333")
    ax2.set_ylim(-1, .5); ax2.set_yticks([]); ax2.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_split_timeline.png", dpi=200); plt.close(fig)


def short(r):
    if r.model == "Ensemble":
        p = dict(kv.split("=") for kv in r.params.split(";"))
        return f"Ensemble {p['members']} ({p['rule']})"
    p = "" if r.params == "-" or pd.isna(r.params) else ", " + r.params.replace("target=", "").replace(";weighted=1", ", weighted").replace(";weighted=0", "")
    return f"{r.model} ({str(r.features)[:2]}{p})" if str(r.features).startswith("F") else r.model


# ------------------------------------------------------------------ system architecture
def system_architecture(sel):
    fig, ax = canvas(12, 7.2)
    ax.text(.5, .975, "RespiPredict: final system architecture", ha="center", va="top", fontsize=13, weight="bold")
    # layer 1: sources
    box(ax, .03, .72, .2, .17, "WHO FluNet\nweekly KSA surveillance\nspecimens, INF A / INF B\n2017-01 .. 2026-07", C["data"])
    box(ax, .03, .5, .2, .17, "NOAA ISD stations\nhourly temperature, dew point\n-> weekly, to 2019-W21", C["data"])
    box(ax, .03, .28, .2, .17, "Open-Meteo archive\n8 Saudi cities, weekly\nfrom 2019-W22", C["data"])
    # layer 2: preparation
    box(ax, .28, .6, .2, .29, "1. Data preparation\nISO-week calendar (no gaps)\nmissing = NaN, never 0\nimplied zeros flagged\n"
        "positivity = INF_ALL / tested\n< 10 specimens -> not a target\nper-source weather anomalies\n(climatology <= 2021)", C["proc"])
    box(ax, .28, .28, .2, .27, "2. Leakage-safe features\n(origin week t, data <= t)\npositivity lags 0-3, roll-4, diff\n"
        "Influenza A share, tests\nweather anomalies (F3)\nseason sin/cos of t+h", C["proc"])
    # layer 3: models
    box(ax, .53, .28, .2, .61, "3. Rolling-origin models\n(refit on data <= t)\n\nBaselines: persistence,\nseasonal naive, climatology\n\n"
        "ARIMA(2,0,1), SARIMAX\n\nRidge, ElasticNet\n\nRandom Forest\nLightGBM, HistGBM\n\nLSTM (1 layer)\n\nEnsembles (RLP, all6)\n\n12 setups per ML family:\nF1/F2/F3 x level/delta\nx weights off/on", C["model"])
    # layer 4: selection + evaluation
    box(ax, .78, .66, .2, .23, "4. Selection (validation 2022-23)\nlowest validation MAE\nper horizon h = 1, 2, 4\n"
        + "\n".join(f"h={r.h}: {short(r)}" for r in sel.itertuples()), C["eval"])
    box(ax, .78, .38, .2, .24, "5. Test evaluation (2024+)\nMAE, RMSE, skill vs persistence\nblock bootstrap + DM test\n"
        "peak timing / magnitude\nfeature ablation, SHAP\nconformal intervals 80/95%", C["eval"])
    box(ax, .53, .05, .45, .16, "6. Outputs\nforecast of positivity for the next 1, 2 and 4 weeks + 80% / 95% prediction intervals\n"
        "CSV results, figures, interactive dashboard (history, forecasts, intervals, model comparison)", C["out"])
    box(ax, .03, .05, .45, .16, "Quality gate: automated leakage tests (pytest)\nfuture-scramble test, target-week test, fold-only scaling,\n"
        "climatology before validation, selection on validation only,\nconformal uses realised residuals only", "#f4f4f4")
    for yy in (.805, .585, .365):
        arrow(ax, (.23, yy), (.28, .745 if yy > .7 else (.68 if yy > .5 else .42)))
    arrow(ax, (.38, .6), (.38, .55))
    arrow(ax, (.48, .42), (.53, .55))
    arrow(ax, (.73, .78), (.78, .78))
    arrow(ax, (.88, .66), (.88, .62))
    arrow(ax, (.88, .38), (.80, .21))
    arrow(ax, (.48, .13), (.53, .13), style="<|-|>", ls="--")
    fig.savefig(FIG / "fig_system_architecture.png", dpi=200); plt.close(fig)


# ------------------------------------------------------------------ framework (Fig 2.3)
def framework():
    fig, ax = canvas(12, 3.2)
    ax.text(.5, .95, "Methodological framework of the study", ha="center", va="top", fontsize=12, weight="bold")
    steps = [("Surveillance\n+ weather data", "FluNet (KSA)\nNOAA, Open-Meteo", C["data"]),
             ("Target\ndefinition", "weekly influenza\npositivity rate", C["proc"]),
             ("Leakage-safe\nfeatures", "lags, A-share, tests,\nweather anomalies", C["proc"]),
             ("Forecasting\nmodels", "baselines, (S)ARIMA,\nlinear, trees,\nLSTM, ensembles", C["model"]),
             ("Rolling-origin\nvalidation", "selection on\n2022-2023 only", C["eval"]),
             ("Test +\nuncertainty", "bootstrap, peaks,\nconformal PIs", C["eval"]),
             ("Decision\nsupport", "1-4 week forecasts\non a dashboard", C["out"])]
    w, gap = .1, .04
    x0 = (1 - (len(steps) * w + (len(steps) - 1) * gap)) / 2
    for i, (t, s, c) in enumerate(steps):
        x = x0 + i * (w + gap)
        box(ax, x, .24, w, .56, t + "\n\n" + s, c, fs=9.5, lh=.1)
        if i:
            arrow(ax, (x - gap + .003, .52), (x - .003, .52))
    ax.text(.5, .07, "Research gaps addressed: leakage control, comparison with naive baselines, value of environmental "
            "features, quantified uncertainty", ha="center", fontsize=8.5, style="italic", color="#333")
    fig.savefig(FIG / "fig_framework.png", dpi=200); plt.close(fig)


# ------------------------------------------------------------------ LSTM
def lstm(hidden_by_h):
    from models import LstmForecaster as L
    k = len(FEATURE_SETS["F2_+composition_tests"]) + len(SEASONAL)
    hs = sorted(set(hidden_by_h.values()))
    H = "/".join(map(str, hs))
    fig, ax = canvas(12, 3.8)
    ax.text(.5, .96, "LSTM forecaster as implemented", ha="center", va="top", fontsize=12, weight="bold")
    box(ax, .02, .3, .17, .48, f"Input tensor\n{L.WINDOW} weeks x {k} features\n(t-7 .. t)\n\n12 F2 features\n+ 2 seasonal (sin, cos)\n"
        "standardised on\nthe training fold", C["data"])
    # unrolled cells
    for i in range(4):
        x = .24 + i * .095
        lab = ["t-7", "t-6", "...", "t"][i]
        box(ax, x, .45, .065, .17, f"LSTM\ncell\n{lab}", C["model"], fs=8, bold_first=False)
        if i:
            arrow(ax, (x - .028, .535), (x - .002, .535))
        arrow(ax, (x + .0325, .3), (x + .0325, .45))
        ax.text(x + .0325, .27, f"x({lab})", ha="center", fontsize=8)
    ax.text(.42, .72, f"1 LSTM layer, hidden size H = {H}\n(chosen on validation: " +
            ", ".join(f"h={h}: {v}" for h, v in hidden_by_h.items()) + ")", ha="center", fontsize=8.5)
    box(ax, .64, .41, .1, .25, f"last hidden\nstate h_t\n(H values)\n\nDropout\np = 0.2", C["proc"], fs=8.5)
    arrow(ax, (.6, .535), (.64, .535))
    box(ax, .77, .41, .08, .25, "Linear\nH -> 1", C["proc"], fs=9)
    arrow(ax, (.745, .535), (.77, .535))
    box(ax, .88, .41, .095, .25, "Output\nforecast of\npositivity\nat t+h", C["out"], fs=9)
    arrow(ax, (.855, .535), (.88, .535))
    arrow(ax, (.19, .535), (.24, .535))
    ax.text(.5, .08, f"Training: Adam lr={L.LR}, MSE, up to {L.EPOCHS} epochs, early stopping (patience {L.PATIENCE}) on the last 15% "
            f"of the training fold, gradient clipping 1.0, ensemble of {len(L.SEEDS)} seeds, refit every {L.REFIT} weeks. "
            "One network per horizon h = 1, 2, 4.", ha="center", fontsize=8.5, color="#333", wrap=True)
    fig.savefig(FIG / "fig_lstm_architecture.png", dpi=200); plt.close(fig)


# ------------------------------------------------------------------ Ch.3 figures
def preprocessing():
    fig, ax = canvas(12, 3.0)
    ax.text(.5, .96, "Preprocessing pipeline (weekly, leakage-safe)", ha="center", va="top", fontsize=12, weight="bold")
    steps = [("Raw data", "WHO FluNet KSA\n(weekly specimens,\nINF A / INF B)\nNOAA + Open-Meteo\nweather", C["data"]),
             ("3.4.1 Data cleaning", "continuous ISO-week\ncalendar; missing\n= NaN, never 0;\nimplied zeros\nflagged", C["proc"]),
             ("3.4.2 Integration", "merge surveillance\nand weather on\nISO year + week", C["proc"]),
             ("3.4.3 Transformation", "positivity rate;\n< 10 specimens ->\nnot a target;\nweather anomalies\n(clim. <= 2021)", C["proc"]),
             ("3.4.4 Features", "lags 0-3, roll-4,\ndiff, A-share,\ntests, anomalies,\nseason sin/cos", C["proc"]),
             ("3.4.5 Split", "train <= 2021\nvalidation\n2022-2023\ntest 2024+", C["eval"])]
    w, gap = .135, .03
    x0 = (1 - (len(steps) * w + (len(steps) - 1) * gap)) / 2
    for i, (t, sub, c) in enumerate(steps):
        x = x0 + i * (w + gap)
        box(ax, x, .2, w, .62, t + "\n\n" + sub, c, fs=9, lh=.1)
        if i:
            arrow(ax, (x - gap + .003, .51), (x - .003, .51))
    ax.text(.5, .07, "No interpolation, no back-filling and no global scaling: imputation and standardisation are fitted "
            "inside each training fold (3.6.1)", ha="center", fontsize=8.5, style="italic", color="#333")
    fig.savefig(FIG / "fig_preprocessing.png", dpi=200); plt.close(fig)


def target_features():
    fig, ax = canvas(12, 3.5)
    ax.text(.5, .965, "Target variable, predictor sets and baseline models", ha="center", va="top", fontsize=12, weight="bold")
    box(ax, .02, .12, .2, .72, "Target\n\npositivity rate of\nweek t + h\n\ny(t+h) = P / N\n\nh = 1, 2, 4 weeks\n"
        "valid if N >= 10", C["out"], fs=9.5, lh=.08)
    box(ax, .27, .12, .46, .72, "Predictor sets (known at the end of week t)", C["proc"], fs=10, lh=.08)
    cols = [("F1: positivity history", "pos_lag0..lag3\npos_roll4, pos_diff1\nobs_missing\ncovid flag"),
            ("F2 = F1 +", "share_A_lag0\nshare_A_roll4\nlog_tests_lag0\ntests_growth"),
            ("F3 = F2 + weather", "temp_anom\nhum_anom\ntemp_anom_roll4\nhum_anom_roll4")]
    for i, (t, sub) in enumerate(cols):
        box(ax, .29 + i * .15, .22, .125, .48, t + "\n\n" + sub, "#ffffff", fs=8.5, lh=.08)
    ax.text(.5, .15, "+ calendar terms sin / cos of the target week (all models)", ha="center", fontsize=8.5, color="#333")
    box(ax, .78, .12, .2, .72, "Baselines\n\nPersistence:\ny(t+h) = y(t)\n\nSeasonal naive:\ny(t+h) = y(t+h-52)\n\n"
        "Climatology:\nmean of the same\ncalendar week in\npast years", C["eval"], fs=9, lh=.07)
    arrow(ax, (.22, .48), (.27, .48), style="<|-")
    arrow(ax, (.73, .48), (.78, .48), style="<|-|>", ls="--")
    fig.savefig(FIG / "fig_target_features.png", dpi=200); plt.close(fig)


def models_fig():
    fig, ax = canvas(12, 3.8)
    ax.text(.5, .965, "Candidate models, selection on validation and test evaluation", ha="center", va="top", fontsize=12, weight="bold")
    ms = [("(S)ARIMA", "ARIMA(2,0,1)+c;\nSARIMAX adds 2\nFourier pairs; Kalman\nfilter for gaps"),
          ("Linear", "Ridge (alpha 1),\nElasticNet\n(alpha 5e-4, l1 0.5)"),
          ("Tree ensembles", "Random Forest,\nLightGBM, HistGBM\n(shallow, fixed\nhyperparameters)"),
          ("LSTM", "1 layer, 16 or 32\nhidden units,\n8-week window"),
          ("Ensembles", "RLP / all6 members;\ninverse-MAE, top-3\nor median")]
    for i, (t, sub) in enumerate(ms):
        box(ax, .03 + i * .19, .5, .16, .36, t + "\n\n" + sub, C["model"], fs=9, lh=.07)
        arrow(ax, (.11 + i * .19, .5), (.11 + i * .19, .42))
    box(ax, .03, .25, .92, .16, "Rolling-origin forecasts on validation (2022-2023): choose family, feature set (F1/F2/F3), target form "
        "(level/delta), sample weighting and ensemble with the lowest validation MAE, separately for h = 1, 2, 4", C["eval"], fs=9.5, bold_first=False)
    arrow(ax, (.49, .25), (.49, .19))
    box(ax, .03, .03, .92, .15, "Single evaluation on the test period (2024+): MAE, RMSE, skill vs persistence, block-bootstrap and "
        "Diebold-Mariano tests, peak timing / magnitude, conformal prediction intervals", C["out"], fs=9.5, bold_first=False)
    fig.savefig(FIG / "fig_models.png", dpi=200); plt.close(fig)


# ------------------------------------------------------------------ implementation (Ch. 5)
def implementation(sel):
    fig, ax = canvas(12, 6.2)
    ax.text(.5, .975, "Implementation: software modules, files and data flow", ha="center", va="top", fontsize=13, weight="bold")
    box(ax, .02, .66, .2, .24, "Raw data\nFluNet CSV export\nNOAA ISD hourly files\nOpen-Meteo API (8 cities)", C["data"])
    box(ax, .27, .66, .2, .24, "build_dataset_v2.py\nweather.py\ncleaning, ISO calendar,\nanomalies (clim. <= 2021)\n-> flu_weekly_v2.csv", C["proc"])
    box(ax, .52, .66, .2, .24, "features.py\nF1 / F2 / F3, anchor,\nseasonal terms of t+h\n(data <= origin t)", C["proc"])
    box(ax, .77, .66, .21, .24, "models.py + run_experiment.py\n201 rolling-origin runs\n+ 18 ensembles\nselection on validation\n-> predictions, selection,\nmetrics_test.csv", C["model"])
    box(ax, .77, .34, .21, .26, "analysis.py\nbootstrap + DM, peaks,\nconformal intervals,\nablation, permutation\nimportance, SHAP\nsensitivity_min_specimens.py", C["eval"])
    box(ax, .52, .34, .2, .26, "forecast_latest.py\nrefit selected model on\nall observed weeks\n-> next 1, 2, 4 weeks\n+ 80% / 95% intervals", C["eval"])
    box(ax, .27, .34, .2, .26, "dashboard/app.py\n(Streamlit + Plotly)\nhistory, forecasts,\nintervals, model\ncomparison, peaks", C["out"])
    box(ax, .02, .34, .2, .26, "Selected per horizon\n(validation 2022-23)\n" + "\n".join(f"h={r.h}: {short(r)}" for r in sel.itertuples()), "#ffffff", fs=8.5)
    box(ax, .02, .05, .96, .2, "Quality gate: test_no_leakage.py (pytest)\nfuture-scramble and target-week tests, fold-only scaling, "
        "climatology before validation, selection sees validation only,\nconformal intervals and ensemble weights use realised "
        "errors only. Environment: Python 3.13, pandas, NumPy, scikit-learn,\nLightGBM, statsmodels, PyTorch, Streamlit "
        "(exact versions in requirements.txt and Table 5.2).", "#f4f4f4", fs=9)
    for a, b in (((.22, .78), (.27, .78)), ((.47, .78), (.52, .78)), ((.72, .78), (.77, .78)), ((.875, .66), (.875, .6)),
                 ((.77, .47), (.72, .47)), ((.52, .47), (.47, .47))):
        arrow(ax, a, b)
    fig.savefig(FIG / "fig_implementation.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    s = pd.read_csv(HERE / "results" / "selection.csv")
    sel = s[s.role == "selected"]
    lb = s[s.role == "best_LSTM"]
    hidden = {int(r.h): int(str(r.params).split("=")[1]) for r in lb.itertuples()} or {1: 32}
    split_timeline(); system_architecture(sel); framework(); lstm(hidden)
    preprocessing(); target_features(); models_fig(); implementation(sel)
    print("written:", *sorted(p.name for p in FIG.glob("*.png")))
