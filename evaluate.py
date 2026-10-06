"""Train every model, compare against the sportsbook line, save results/ for the demo.

Usage: python evaluate.py            (~2-4 min on CPU)
Outputs: results/metrics.csv, results/predictions.csv, results/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baselines import collaborative_filtering, random_forest
from features import TEST, TRAIN, VAL, build, flat
from neural import MLP, LSTMNet, train

OUT = Path("results")
CF_WINDOWS = [2, 3, 4, 5, 7, 10, 14, 21]
BREAK_EVEN = 110 / 210  # at standard -110 odds you must win 52.4% to break even


def ou_metrics(pred, line, actual, min_edge=0.0):
    """Bet OVER if pred > line else UNDER; skip pushes and games with |pred-line| < min_edge."""
    bet = (np.abs(pred - line) >= min_edge) & (actual != line) & (pred != line)
    win = np.sign(pred - line)[bet] == np.sign(actual - line)[bet]
    roi = (win * (100 / 110) - ~win).mean() if bet.any() else np.nan  # profit per 1 unit staked
    return win.mean() if bet.any() else np.nan, bet.sum(), roi


def main():
    OUT.mkdir(exist_ok=True)
    meta, seq, static, y = build()
    tr, va, te = (meta.season.isin(s).to_numpy() for s in (TRAIN, VAL, TEST))
    print(f"games: train {tr.sum()}  val {va.sum()}  test {te.sum()}")

    # standardize inputs with train statistics only
    def z(x):
        m, s = x[tr].mean(0), x[tr].std(0) + 1e-6
        return ((x - m) / s).astype(np.float32)
    seq_z, static_z = z(seq), z(static)
    X = flat(seq_z, static_z)

    preds = {}  # model -> full-length prediction array (NaN where not computed)
    full = lambda: np.full(len(y), np.nan)

    print("mean baseline"); preds["Mean of train"] = np.full(len(y), y[tr].mean())

    print("random forest")
    rf = random_forest(X[tr], y[tr]); preds["Random Forest"] = rf.predict(X)

    print("collaborative filtering: tuning window on validation")
    cf_val = {w: ((collaborative_filtering(meta, va, window=w) - y[va]) ** 2).mean() for w in CF_WINDOWS}
    best_w = min(cf_val, key=cf_val.get)
    print("  val MSE by window:", {w: round(m, 1) for w, m in cf_val.items()}, "-> best", best_w)
    p = full()
    for m in (tr, va, te):
        p[m] = collaborative_filtering(meta, m, window=best_w)
    preds[f"Collaborative Filtering ({best_w}d)"] = p

    print("neural network")
    mlp_fn, mlp_hist = train(MLP(X.shape[1]), (X[tr],), y[tr], (X[va],), y[va], epochs=60, lr=3e-5, weight_decay=1e-2)
    preds["Neural Network"] = mlp_fn((X,))

    print("lstm")
    lstm_fn, lstm_hist = train(LSTMNet(seq.shape[2], static.shape[1]), (seq_z[tr], static_z[tr]), y[tr],
                               (seq_z[va], static_z[va]), y[va], epochs=60, lr=1e-4, weight_decay=1e-2)
    preds["LSTM"] = lstm_fn((seq_z, static_z))

    # extension (paper's "future work"): give the network the book line as an input feature
    print("neural network + book line (extension)")
    line_z = ((meta.line.to_numpy() - meta.line[tr].mean()) / meta.line[tr].std()).astype(np.float32)[:, None]
    Xl = np.hstack([X, line_z])
    mlpl_fn, _ = train(MLP(Xl.shape[1]), (Xl[tr],), y[tr], (Xl[va],), y[va], epochs=60, lr=3e-5, weight_decay=1e-2)
    preds["Neural Network + line (ext.)"] = mlpl_fn((Xl,))

    preds["Sportsbook O/U line"] = meta.line.to_numpy(float)

    # ---- metrics ----
    line, act = meta.line.to_numpy(), y
    rows = []
    for name, p in preds.items():
        mse = lambda m: ((p[m] - y[m]) ** 2).mean()
        row = {"Model": name, "Train MSE": mse(tr), "Val MSE": mse(va), "Test MSE": mse(te)}
        if name != "Sportsbook O/U line":
            for edge in (0, 3, 5):
                hit, n, roi = ou_metrics(p[te], line[te], act[te], edge)
                row[f"Test O/U hit % (edge>={edge})"] = 100 * hit
                row[f"# bets (edge>={edge})"] = n
                if edge == 0:
                    row["Test ROI % (all bets)"] = 100 * roi
        rows.append(row)
    metrics = pd.DataFrame(rows).round(2)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(metrics[["Model", "Train MSE", "Val MSE", "Test MSE", "Test O/U hit % (edge>=0)",
                       "Test ROI % (all bets)", "Test O/U hit % (edge>=5)", "# bets (edge>=5)"]].to_string(index=False))
    print(f"break-even hit rate at -110 odds: {100 * BREAK_EVEN:.1f}%")

    test = meta[te].drop(columns=["home_id", "away_id"]).copy()
    for name, p in preds.items():
        if name != "Sportsbook O/U line":
            test[name] = p[te].round(1)
    test.to_csv(OUT / "predictions.csv", index=False)

    # ---- plots (paper Figs. 4-6) ----
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(list(cf_val), list(cf_val.values()), "o-")
    ax[0].set(title="Collaborative Filtering: window search", xlabel="days of past games", ylabel="validation MSE")
    for a, h, t in ((ax[1], mlp_hist, "Neural Network"), (ax[2], lstm_hist, "LSTM")):
        h = np.array(h)
        a.plot(h[:, 0], label="train"); a.plot(h[:, 1], label="validation")
        a.axhline(((line[va] - y[va]) ** 2).mean(), ls="--", c="gray", label="book line (val)")
        a.set(title=f"{t} training curve", xlabel="epoch", ylabel="MSE", ylim=(150, 600)); a.legend()
    fig.tight_layout(); fig.savefig(OUT / "training_curves.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(test["Neural Network"], test.actual, s=6, alpha=0.4, label="Neural Network")
    ax.scatter(test.line, test.actual, s=6, alpha=0.4, label="Book line")
    ax.plot([170, 260], [170, 260], "k--", lw=1)
    ax.set(xlabel="predicted total", ylabel="actual total", title="Test season 2017-18"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "pred_vs_actual.png", dpi=150)
    print("saved results/")


if __name__ == "__main__":
    main()
