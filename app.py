"""Live demo. Run `python evaluate.py` once, then: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="The Bank is Open", layout="wide")
# no config option for the empty band above the title; trim it so each tab fits on one screen
st.html("<style>[data-testid='stMainBlockContainer']{padding-top:2rem;padding-bottom:1rem}</style>")
st.title("The Bank is Open: AI in NBA Over/Under betting")
st.write("We predict the total points of NBA games, then bet OVER or UNDER against the sportsbook. "
         "All games below are from the **test season 2017-18**, which the models never saw while learning.")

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


game_tab, bank_tab, results_tab, plots_tab = st.tabs(["Pick a game", "Bet the season", "Results", "Plots"])

# each tab: controls in one row, then explanation on the left and table/chart on the right,
# so a tab fits on a laptop screen without scrolling
with game_tab:
    c1, c2 = st.columns(2)
    days = sorted(pred.date.dt.date.unique())
    # calendar limited to the test season; it can't grey out single days, so snap no-game days forward
    day = c1.date_input("Game day", value=days[60], min_value=days[0], max_value=days[-1], format="DD/MM/YYYY")
    if day not in days:
        day = next(d for d in days if d > day)
        c1.caption(f"No games that day, showing the next game day: {day:%d %b %Y}")
    games = pred[pred.date.dt.date == day]
    i = c2.selectbox("Game", games.index, format_func=lambda i: f"{games.away[i].upper()} @ {games.home[i].upper()}")
    g = pred.loc[i]
    left, right = st.columns([2, 3], gap="large")
    with left:
        m1, m2 = st.columns(2)
        m1.metric("Sportsbook O/U line", g.line)
        m2.metric("Actual total", int(g.actual))
        st.write(f"**Final score:** {g.away.upper()} {g.score_away} - {g.score_home} {g.home.upper()}")
        st.write("**O/U line**: the sportsbook's guess of the total points. If a model predicts more than the "
                 "line it bets **OVER**, otherwise **UNDER**. **WIN/LOSS** says whether that bet would have won "
                 "(**PUSH**: landed exactly on the line, money back).")
    # st.table renders HTML, so it follows baseFontSize (st.dataframe draws on a canvas at a fixed small size)
    right.table(pd.DataFrame([{"Model": m, "Predicted total": f"{g[m]:.1f}",
                               "Bet": "OVER" if g[m] > g.line else "UNDER",
                               "Result": outcome(g[m], g.line, g.actual)} for m in models]).set_index("Model"))

with bank_tab:
    c1, c2 = st.columns(2)
    m = c1.selectbox("Model", models, index=models.index("Neural Network"))
    edge = c2.slider("Edge: only bet when model and line differ by at least (points)", 0.0, 10.0, 0.0, 0.5)
    bets = pred[(abs(pred[m] - pred.line) >= edge) & (pred.actual != pred.line)
                & (pred[m] != pred.line)].sort_values("date")
    win = np.sign(bets[m] - bets.line) == np.sign(bets.actual - bets.line)
    profit = np.where(win, 100 / 110, -1.0)
    left, right = st.columns([2, 3], gap="large")
    with left:
        k1, k2, k3 = st.columns(3)
        k1.metric("Bets", len(bets))
        k2.metric("Hit rate", f"{100 * win.mean():.1f}%" if len(bets) else "-")
        k3.metric("Profit (units)", f"{profit.sum():+.1f}")
        st.write("One unit per bet: a win pays +0.91, a loss costs 1, because the sportsbook keeps a fee "
                 "(standard -110 odds). So **52.4%** of bets must win just to break even. **Hit rate**: share "
                 "of bets won. The chart is the running profit; below 0 means losing money.")
    right.line_chart(pd.DataFrame({"bankroll (units)": profit.cumsum()}, index=bets.date.values), height=290)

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

with plots_tab:
    a, b = st.columns([3, 1])
    a.image("results/training_curves.png", width="stretch")
    a.write("Left: Collaborative Filtering's error for different numbers of past days (4 is best). "
            "Middle and right: error after each **epoch** (one pass over the training data). Validation error "
            "rising while training error keeps falling is **overfitting**: memorising the training games.")
    b.image("results/pred_vs_actual.png", width="stretch")
    b.write("Each dot is one test game. Dots on the dashed line would be perfect; "
            "both are widely spread because NBA totals are noisy.")
