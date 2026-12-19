"""v1 - SUPERSEDED by experiments/positivity_rate/run_experiment.py. Leaky: the
target INF_ALL(t) is predicted with positivity_rate(t) = INF_ALL(t)/SPEC_PROCESSED_NB(t)
and with cases_roll4_raw, which also contains INF_ALL(t). The reported R2 is not valid.

Train Random Forest baseline on the real WHO influenza series (doc 3.6.2).

Same chronological train/test split as LSTM/ARIMA (398/100 weeks). Rebuilds
lag/rolling features from the RAW INF_ALL counts (no leaky full-series
scaling - trees don't need scaling anyway). Adds a real temporal feature RF
needs but LSTM gets for free from sequence order: cyclical week-of-year
encoding (week_sin/week_cos), since RF has no memory of ordering.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

train_df = pd.read_csv("Data Set/flu_train_real.csv", parse_dates=["ISO_WEEKSTARTDATE"])
test_df = pd.read_csv("Data Set/flu_test_real.csv", parse_dates=["ISO_WEEKSTARTDATE"])
full = pd.concat([train_df, test_df], ignore_index=True).sort_values("ISO_WEEKSTARTDATE").reset_index(drop=True)

full["cases_lag1_raw"] = full["INF_ALL"].shift(1)
full["cases_lag4_raw"] = full["INF_ALL"].shift(4)
full["cases_lag8_raw"] = full["INF_ALL"].shift(8)
full["cases_roll4_raw"] = full["INF_ALL"].rolling(4).mean()
full["week_sin"] = np.sin(2 * np.pi * full["ISO_WEEK"] / 52)
full["week_cos"] = np.cos(2 * np.pi * full["ISO_WEEK"] / 52)

feature_cols = ["cases_lag1_raw", "cases_lag4_raw", "cases_lag8_raw", "cases_roll4_raw",
                 "positivity_rate", "rsv_surveillance_active", "temperature_C", "humidity_%",
                 "week_sin", "week_cos"]
full = full.dropna(subset=feature_cols).reset_index(drop=True)

n_train = len(train_df)
is_test = full["ISO_WEEKSTARTDATE"] > train_df["ISO_WEEKSTARTDATE"].max()

X_train = full.loc[~is_test, feature_cols]
y_train = full.loc[~is_test, "INF_ALL"]
X_test = full.loc[is_test, feature_cols]
y_test = full.loc[is_test, "INF_ALL"]
print(f"Rows -> train: {len(X_train)}, test: {len(X_test)}")

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print()
print("=== Random Forest test performance (real INF_ALL scale) ===")
print(f"MAE:  {mae:.2f} cases/week")
print(f"RMSE: {rmse:.2f} cases/week")
print(f"R2:   {r2:.4f}")
print()
print("Feature importances:")
for name, imp in sorted(zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {name:<24s} {imp:.3f}")

pd.DataFrame({
    "date": full.loc[is_test, "ISO_WEEKSTARTDATE"],
    "actual_INF_ALL": y_test.to_numpy(),
    "predicted_INF_ALL": preds,
}).to_csv("Data Set/rf_test_predictions.csv", index=False)
print("Saved: Data Set/rf_test_predictions.csv")
