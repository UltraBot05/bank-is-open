"""Neural models (paper sections 4.2 and 4.3): fully-connected network and LSTM."""
import copy

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    """Paper Fig. 2: input -> 500 -> 100 -> 20 -> 1 with ReLU."""
    def __init__(self, n_in, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 500), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(500, 100), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(100, 20), nn.ReLU(),
            nn.Linear(20, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


class LSTMNet(nn.Module):
    """Paper Fig. 3: LSTM (hidden 20) over the past 3 games, then a FC layer.
    We also feed the static features (rest days, season averages) into the FC layer."""
    def __init__(self, n_seq, n_static, hidden=20, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden + n_static, 1)

    def forward(self, seq, static):
        _, (h, _) = self.lstm(seq)
        return self.fc(torch.cat([self.drop(h[-1]), static], 1)).squeeze(1)


def train(model, X_tr, y_tr, X_va, y_va, epochs=100, lr=1e-3, weight_decay=1e-3, batch=64, seed=0):
    """Mini-batch Adam on MSE. X_* are tuples of arrays (the model's forward args).
    Keeps the weights with the best validation MSE (early stopping).
    Returns (predict_fn, history) where history = [(train_mse, val_mse), ...] in points^2."""
    torch.manual_seed(seed)
    mu, sd = y_tr.mean(), y_tr.std()  # standardize the target, undo at predict time
    T = lambda xs: [torch.tensor(x, dtype=torch.float32) for x in xs]
    Xt, Xv = T(X_tr), T(X_va)
    yt = torch.tensor((y_tr - mu) / sd, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    def predict(xs):
        model.eval()
        with torch.no_grad():
            return model(*T(xs)).numpy() * sd + mu

    best, best_state, hist = np.inf, None, []
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(yt)).split(batch):
            opt.zero_grad()
            nn.functional.mse_loss(model(*[x[idx] for x in Xt]), yt[idx]).backward()
            opt.step()
        tr, va = ((predict(X_tr) - y_tr) ** 2).mean(), ((predict(X_va) - y_va) ** 2).mean()
        hist.append((tr, va))
        if va < best:
            best, best_state = va, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return predict, hist
