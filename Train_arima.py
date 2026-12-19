"""v1 - SUPERSEDED by the ARIMA in experiments/positivity_rate/run_experiment.py.
Fits on the v1 INF_ALL series, whose 3 missing 2020 weeks were interpolated
from the following week and whose blanks were zero-filled.

Train ARIMA baseline on the real WHO influenza series (doc section 3.6.1).

Uses the same chronological train/test split as the LSTM run (398/100 weeks)
so all three models are compared on identical held-out weeks.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA

train_df = pd.read_csv("Data Set/flu_train_real.csv", parse_dates=["ISO_WEEKSTARTDATE"])
test_df = pd.read_csv("Data Set/flu_test_real.csv", parse_dates=["ISO_WEEKSTARTDATE"])

train_series = train_df.set_index("ISO_WEEKSTARTDATE")["INF_ALL"].asfreq("7D")
test_series = test_df.set_index("ISO_WEEKSTARTDATE")["INF_ALL"].asfreq("7D")

# Weekly influenza counts: strong annual seasonality (~52 weeks), non-stationary
# level -> d=1 differencing, low-order AR/MA terms (kept small since n=398 is
# a small sample for a heavier seasonal-ARIMA fit).
order = (2, 1, 2)
model = ARIMA(train_series, order=order)
fit = model.fit()
print(fit.summary().tables[0])

# Rolling one-step-ahead forecast: after each real test week is observed,
# it's appended to history before forecasting the next one (standard
# walk-forward evaluation for time-series baselines).
history = train_series.copy()
preds = []
for date, actual in test_series.items():
    step_fit = ARIMA(history, order=order).fit()
    forecast = step_fit.forecast(steps=1)
    preds.append(forecast.iloc[0])
    history = pd.concat([history, pd.Series([actual], index=[date])])

preds = np.array(preds)
actuals = test_series.to_numpy()

mae = mean_absolute_error(actuals, preds)
rmse = np.sqrt(mean_squared_error(actuals, preds))
r2 = r2_score(actuals, preds)

print()
print("=== ARIMA(2,1,2) test performance (walk-forward, real INF_ALL scale) ===")
print(f"MAE:  {mae:.2f} cases/week")
print(f"RMSE: {rmse:.2f} cases/week")
print(f"R2:   {r2:.4f}")

pd.DataFrame({
    "date": test_series.index,
    "actual_INF_ALL": actuals,
    "predicted_INF_ALL": preds,
}).to_csv("Data Set/arima_test_predictions.csv", index=False)
print("Saved: Data Set/arima_test_predictions.csv")
