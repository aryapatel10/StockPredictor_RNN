"""
Predict the next minute's closing price with an RNN, and check whether it beats
simple baselines.

    python stock_predictor.py

The model predicts the *change* from the last close, not the price itself. Rows
are split in time order (60% train, 20% validation, 20% test) and scaling uses
training rows only, so nothing from the test period reaches the model.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DATA_PATH = Path(__file__).parent / "stock_data.csv"
# Volume is left out: in this file it only counts up by 1 each row.
PRICES = ["Open", "High", "Low", "Close"]
SEQ_LENGTH = 30


class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size=32):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1]).squeeze(-1)


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def split_points(n_rows):
    """Rows before the first point train, up to the second validate, the rest test."""
    return int(n_rows * 0.6), int(n_rows * 0.8)


def make_features(data):
    """Each price relative to the previous close. Row 0 has no previous close."""
    prices = data[PRICES].to_numpy(dtype=float)
    features = np.zeros_like(prices)
    features[1:] = prices[1:] - prices[:-1, [PRICES.index("Close")]]
    return features


def fit_scaler(features, train_end):
    """Mean and standard deviation of the training rows only."""
    train = features[1:train_end]
    return train.mean(axis=0), train.std(axis=0)


def make_windows(scaled, start, end):
    """Inputs for target rows start..end-1: the SEQ_LENGTH rows before each one."""
    start = max(start, SEQ_LENGTH + 1)
    x = np.stack([scaled[i - SEQ_LENGTH : i] for i in range(start, end)])
    y = scaled[start:end, PRICES.index("Close")]
    return torch.tensor(x).float(), torch.tensor(y).float()


def train_model(train, val, seed=0, max_epochs=100, patience=10):
    """Train with early stopping and return the model with the best validation loss."""
    torch.manual_seed(seed)
    model = SimpleRNN(len(PRICES))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    x, y = train
    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        for batch in torch.randperm(len(x)).split(32):
            optimizer.zero_grad()
            loss_fn(model(x[batch]), y[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val[0]), val[1]).item()
        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs == patience:
                break
    model.load_state_dict(best_state)
    return model


def score(predicted, actual):
    error = predicted - actual
    return {
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt((error**2).mean()),
        "Within 5%": (np.abs(error / actual) <= 0.05).mean() * 100,
    }


def run(data, seeds=5):
    """Return (scores table, actual closes, RNN predictions from the first seed)."""
    train_end, val_end = split_points(len(data))
    features = make_features(data)
    mean, std = fit_scaler(features, train_end)
    scaled = (features - mean) / std
    train = make_windows(scaled, 0, train_end)
    val = make_windows(scaled, train_end, val_end)
    x_test, _ = make_windows(scaled, val_end, len(data))

    close = data["Close"].to_numpy(dtype=float)
    actual, last_close = close[val_end:], close[val_end - 1 : -1]
    c = PRICES.index("Close")
    rnn = []
    for seed in range(seeds):
        model = train_model(train, val, seed)
        with torch.no_grad():
            change = model(x_test).numpy()
        rnn.append(last_close + change * std[c] + mean[c])

    rows = {
        "Average training price": score(np.full(len(actual), close[:train_end].mean()), actual),
        "Repeat the last close": score(last_close, actual),
    }
    rows.update({f"RNN (seed {s})": score(p, actual) for s, p in enumerate(rnn)})
    return pd.DataFrame(rows).T, actual, rnn[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the RNN and compare it with baselines.")
    parser.add_argument("--data", default=DATA_PATH)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    table, _, _ = run(load_data(args.data), args.seeds)
    print(table.round(3).to_string())
