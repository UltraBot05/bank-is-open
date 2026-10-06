"""Live demo. Run `python evaluate.py` once, then: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="The Bank is Open", layout="wide")
st.title("The Bank is Open: AI in NBA Over/Under betting")
st.write("We predict the total points of NBA games, then bet OVER or UNDER against the sportsbook. "
         "Everything below is the **test season 2017-18**: games the models never saw while learning.")

# plain-English display names, same as the slides
NAMES = {"Mean of train": "Guess the average", "Collaborative Filtering (4d)": "Collaborative Filtering (4 days)",
         "Neural Network + line (ext.)": "Neural Network + line as input"}
pred = pd.read_csv("results/predictions.csv", parse_dates=["date"]).rename(columns=NAMES)
metrics = pd.read_csv("results/metrics.csv").replace({"Model": NAMES})
META = ["season", "date", "home", "away", "score_home", "score_away", "line", "actual"]
models = [c for c in pred.columns if c not in META]


def outcome(p, line, actual):
    if actual == line or p == line:
        return "PUSH"
    return "WIN" if np.sign(p - line) == np.sign(actual - line) else "LOSS"


game_tab, bank_tab, results_tab = st.tabs(["Pick a game", "Bet the season", "Results"])

with game_tab:
    day = st.selectbox("Game day", sorted(pred.date.dt.date.unique()), index=60)
    games = pred[pred.date.dt.date == day]
    i = st.selectbox("Game", games.index, format_func=lambda i: f"{games.away[i].upper()} @ {games.home[i].upper()}")
    g = pred.loc[i]
    c1, c2, c3 = st.columns(3)
    c1.metric("Sportsbook O/U line", g.line)
    c2.metric("Actual total", int(g.actual))
    c3.metric("Final score", f"{g.away.upper()} {g.score_away} - {g.score_home} {g.home.upper()}")
    st.write("**O/U line**: the sportsbook's guess of the total points. If a model predicts more than the line "
             "it bets **OVER**, otherwise **UNDER**. **WIN/LOSS** says whether that bet would have won "
             "(**PUSH**: the total landed exactly on the line, money back).")
    # st.table renders HTML, so it follows baseFontSize (st.dataframe draws on a canvas at a fixed small size)
    st.table(pd.DataFrame([{"Model": m, "Predicted total": f"{g[m]:.1f}",
                            "Bet": "OVER" if g[m] > g.line else "UNDER",
                            "Result": outcome(g[m], g.line, g.actual)} for m in models]).set_index("Model"))

with bank_tab:
    st.write("Bet 1 unit on every game. A win pays +0.91 units, a loss costs 1 unit, because the sportsbook "
             "keeps a fee (standard -110 odds). So you must win **52.4%** of bets just to break even.")
    m = st.selectbox("Model", models, index=models.index("Neural Network"))
    edge = st.slider("Edge: only bet when the model and the line differ by at least this many points",
                     0.0, 10.0, 0.0, 0.5)
    bets = pred[(abs(pred[m] - pred.line) >= edge) & (pred.actual != pred.line)
                & (pred[m] != pred.line)].sort_values("date")
    win = np.sign(bets[m] - bets.line) == np.sign(bets.actual - bets.line)
    profit = np.where(win, 100 / 110, -1.0)
    c1, c2, c3 = st.columns(3)
    c1.metric("Bets placed", len(bets))
    c2.metric("Hit rate", f"{100 * win.mean():.1f}%" if len(bets) else "-")
    c3.metric("Profit (units)", f"{profit.sum():+.1f}")
    st.write("**Hit rate**: share of bets won. The chart is the running profit over the season; "
             "below 0 means the model is losing money.")
    st.line_chart(pd.DataFrame({"bankroll (units)": profit.cumsum()}, index=bets.date.values))

with results_tab:
    cols = {"Train MSE": "Train MSE", "Val MSE": "Val MSE", "Test MSE": "Test MSE",
            "Test O/U hit % (edge>=0)": "Hit %", "Test ROI % (all bets)": "ROI %",
            "Test O/U hit % (edge>=5)": "Hit % (edge 5+)"}
    st.table(metrics.set_index("Model")[list(cols)].rename(columns=cols).map(
        lambda v: "" if pd.isna(v) else f"{v:.1f}"))
    st.write("**MSE** (mean squared error): the average of (prediction minus real total)². Lower is better; "
             "its square root is the typical miss in points (√321 ≈ 18 for the sportsbook). "
             "**Train / Val / Test**: the seasons used to learn / to tune settings / as the unseen final exam. "
             "**Hit %**: share of OVER/UNDER bets won (52.4% needed to profit). **ROI %**: profit per unit bet. "
             "**Hit % (edge 5+)**: only games where the model and the line differ by 5+ points.")
    st.image("results/training_curves.png")
    st.write("Left: Collaborative Filtering's error for different numbers of past days (4 is best). "
             "Middle and right: error after each **epoch** (one pass over the training data). Validation error "
             "rising while training error keeps falling is **overfitting**: memorising the training games.")
    st.image("results/pred_vs_actual.png", width=600)
    st.write("Each dot is one test game: predicted total vs real total. Dots on the dashed line would be perfect. "
             "Both the network and the sportsbook are widely spread, because NBA totals are very noisy.")
