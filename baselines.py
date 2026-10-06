"""Baseline models (paper sections 4 and 4.1): Random Forest and Collaborative Filtering."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def random_forest(X, y, seed=0):
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.3,
                                 n_jobs=-1, random_state=seed).fit(X, y)


def _fit_mf(h, a, y, n, rank, reg, iters, lr, rng):
    """Biased matrix factorization on the sparse home x away matrix A:
    A[i, j] ~ mu + bh[i] + ba[j] + U[i] . V[j], fit only on observed entries."""
    mu, sd = y.mean(), y.std() + 1e-6
    t = (y - mu) / sd  # work in standardized units so one learning rate fits all windows
    bh, ba = np.zeros(n), np.zeros(n)
    U, V = rng.normal(0, 0.1, (n, rank)), rng.normal(0, 0.1, (n, rank))
    for _ in range(iters):
        e = bh[h] + ba[a] + (U[h] * V[a]).sum(1) - t
        gU, gV = reg * U, reg * V
        np.add.at(gU, h, e[:, None] * V[a])
        np.add.at(gV, a, e[:, None] * U[h])
        bh -= lr * (np.bincount(h, e, n) + reg * bh)
        ba -= lr * (np.bincount(a, e, n) + reg * ba)
        U -= lr * gU
        V -= lr * gV
    return lambda hh, aa: mu + sd * (bh[hh] + ba[aa] + (U[hh] * V[aa]).sum(1))


def collaborative_filtering(meta, target_mask, window=5, rank=3, reg=0.5, iters=200, lr=0.05, seed=0):
    """For every game day, factorize the matrix of games from the previous `window`
    days and predict that day's games. Like the paper, uses no team features."""
    rng = np.random.default_rng(seed)
    ids = {t: i for i, t in enumerate(np.unique(np.r_[meta.home_id, meta.away_id]))}
    h, a = meta.home_id.map(ids).to_numpy(), meta.away_id.map(ids).to_numpy()
    y, dates = meta.actual.to_numpy(float), meta.date.to_numpy()
    pred = np.full(len(meta), np.nan)
    for d in np.unique(dates[target_mask]):
        past = (dates < d) & (dates >= d - np.timedelta64(window, "D"))
        today = target_mask & (dates == d)
        if past.sum() < 5:  # season opener: nothing to factorize, fall back to recent mean
            pred[today] = y[dates < d][-200:].mean() if (dates < d).any() else y.mean()
            continue
        f = _fit_mf(h[past], a[past], y[past], len(ids), rank, reg, iters, lr, rng)
        pred[today] = f(h[today], a[today])
    return pred[target_mask]


if __name__ == "__main__":
    # self-check: MF recovers a planted bias structure
    rng = np.random.default_rng(1)
    h, a = rng.integers(0, 10, 400), rng.integers(0, 10, 400)
    bias = rng.normal(0, 5, 10)
    y = 200 + bias[h] + bias[a]
    f = _fit_mf(h, a, y, 10, rank=2, reg=0.01, iters=500, lr=0.01, rng=rng)
    assert np.abs(f(h, a) - y).mean() < 1.0, np.abs(f(h, a) - y).mean()
    print("ok")
