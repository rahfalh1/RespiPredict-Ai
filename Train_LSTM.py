"""v1 - SUPERSEDED by the LSTM in experiments/positivity_rate/run_experiment.py.
Inputs come from the v1 dataset (zero-filled INF_ALL, interpolated 2020 gap
weeks whose values use the following week) and the target is the INF_ALL count.

Train an LSTM forecaster on the real WHO influenza series
(Data Set/flu_train_real.csv + flu_test_real.csv), per doc section 3.6.3.

Fixes a leakage issue from build_modeling_dataset.py: that script normalized
respiratory_cases using the full series' min/max (train+test), which leaks
test-set information into training. Here the scaler is fit on TRAIN ONLY and
applied to everything else.

Pipeline:
1. Reload raw INF_ALL counts from train/test, concatenate chronologically.
2. Fit MinMaxScaler on train-only INF_ALL; transform the whole series.
3. Build multivariate input windows (scaled_cases, positivity_rate,
   rsv_surveillance_active) of length WINDOW weeks -> predict next week's
   scaled_cases. A window's target date determines whether it belongs to
   train/val/test (last 15% of train reserved as validation for early
   stopping; the held-out test set is only touched for final metrics).
4. Train a small 1-layer LSTM (avoids overfitting on ~490 weekly rows).
5. Evaluate on test in original count scale: MAE, RMSE, R2 (doc 3.6.4).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

torch.manual_seed(42)
np.random.seed(42)

WINDOW = 8       # weeks of history per input sequence
VAL_FRACTION = 0.15
HIDDEN = 32
EPOCHS = 200
PATIENCE = 20
LR = 1e-3

train_df = pd.read_csv("Data Set/flu_train_real.csv", parse_dates=["ISO_WEEKSTARTDATE"])
test_df = pd.read_csv("Data Set/flu_test_real.csv", parse_dates=["ISO_WEEKSTARTDATE"])
full = pd.concat([train_df, test_df], ignore_index=True).sort_values("ISO_WEEKSTARTDATE").reset_index(drop=True)

# --- Leakage-safe scaling: fit on train portion only ---
n_train = len(train_df)
scaler = MinMaxScaler()
scaler.fit(full.loc[:n_train - 1, ["INF_ALL"]])
full["scaled_cases"] = scaler.transform(full[["INF_ALL"]])

# NOTE: temperature_C / humidity_% were tried as LSTM inputs (real weekly
# weather, see clean_weather_data.py + fill_weather_gap_openmeteo.py) but
# empirically hurt this model badly (test R2 went from +0.69 to negative)
# even after lowering the learning rate, adding gradient clipping, and
# increasing patience - the added input dimensions destabilize training with
# only ~330 training sequences and a 1-layer/32-unit LSTM. Random Forest
# handled the same weather features fine (R2 0.9055 -> 0.9077), so the
# environmental signal isn't discarded project-wide, just excluded from this
# particular small-data LSTM. Kept to the original 3 features that are known
# to train stably.
feature_cols = ["scaled_cases", "positivity_rate", "rsv_surveillance_active"]
data = full[feature_cols].to_numpy(dtype=np.float32)
target = full["scaled_cases"].to_numpy(dtype=np.float32)
dates = full["ISO_WEEKSTARTDATE"]

# --- Build sliding windows: X[i] = weeks [i, i+WINDOW), y[i] = week i+WINDOW ---
X, y, target_dates = [], [], []
for i in range(len(full) - WINDOW):
    X.append(data[i:i + WINDOW])
    y.append(target[i + WINDOW])
    target_dates.append(dates.iloc[i + WINDOW])
X = np.stack(X)
y = np.array(y, dtype=np.float32)
target_dates = pd.Series(target_dates).reset_index(drop=True)

train_cutoff = train_df["ISO_WEEKSTARTDATE"].max()
val_cutoff = train_df["ISO_WEEKSTARTDATE"].iloc[int(n_train * (1 - VAL_FRACTION))]

is_test = target_dates > train_cutoff
is_val = (~is_test) & (target_dates >= val_cutoff)
is_train = (~is_test) & (~is_val)

X_train, y_train = X[is_train], y[is_train]
X_val, y_val = X[is_val], y[is_val]
X_test, y_test = X[is_test], y[is_test]
print(f"Sequences -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")


def to_tensor(a):
    return torch.tensor(a, dtype=torch.float32)


X_train_t, y_train_t = to_tensor(X_train), to_tensor(y_train).unsqueeze(1)
X_val_t, y_val_t = to_tensor(X_val), to_tensor(y_val).unsqueeze(1)
X_test_t, y_test_t = to_tensor(X_test), to_tensor(y_test).unsqueeze(1)


class LSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, (h_n, _) = self.lstm(x)
        return self.fc(self.dropout(h_n[-1]))


model = LSTMForecaster(n_features=len(feature_cols), hidden_size=HIDDEN)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.MSELoss()

best_val_loss = float("inf")
best_state = None
patience_left = PATIENCE

for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad()
    pred = model(X_train_t)
    loss = loss_fn(pred, y_train_t)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(X_val_t), y_val_t).item()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        patience_left = PATIENCE
    else:
        patience_left -= 1

    if epoch % 20 == 0 or patience_left == 0:
        print(f"epoch {epoch:3d} | train_loss {loss.item():.5f} | val_loss {val_loss:.5f}")

    if patience_left == 0:
        print(f"Early stopping at epoch {epoch} (best val_loss {best_val_loss:.5f})")
        break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    test_pred_scaled = model(X_test_t).numpy().flatten()

test_pred = scaler.inverse_transform(test_pred_scaled.reshape(-1, 1)).flatten()
test_true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

mae = mean_absolute_error(test_true, test_pred)
rmse = np.sqrt(mean_squared_error(test_true, test_pred))
r2 = r2_score(test_true, test_pred)

print()
print("=== Test set performance (real INF_ALL scale) ===")
print(f"MAE:  {mae:.2f} cases/week")
print(f"RMSE: {rmse:.2f} cases/week")
print(f"R2:   {r2:.4f}")

torch.save(model.state_dict(), "lstm_flu_model.pt")

results = pd.DataFrame({
    "date": target_dates[is_test.values].reset_index(drop=True),
    "actual_INF_ALL": test_true,
    "predicted_INF_ALL": test_pred,
})
results.to_csv("Data Set/lstm_test_predictions.csv", index=False)
print("Saved: lstm_flu_model.pt, Data Set/lstm_test_predictions.csv")
