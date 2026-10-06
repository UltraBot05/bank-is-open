"""Build the featurized dataset (paper section 3.2).

For every game we look at both teams' previous 3 games. Each past game gives
the team's own box-score stats plus that game's opponent's season-to-date
averages (to account for opponent strength). Static features: days of rest,
each team's season-to-date averages, and one-hot team identity.

Target = total points scored. The sportsbook O/U line is kept only for
evaluation, never as a feature (same as the paper).
"""
import numpy as np
import pandas as pd
from nba_api.stats.static import teams

ODDS = "data/nba_2008-2026.csv"
LOGS = "data/gamelogs.csv"
N_PAST = 3
TRAIN, VAL, TEST = [2013, 2014, 2015, 2016], [2017], [2018]  # paper's split

# odds-CSV team codes that differ from NBA abbreviations
CODE_FIX = {"gs": "GSW", "sa": "SAS", "utah": "UTA", "no": "NOP", "ny": "NYK", "wsh": "WAS"}
TEAM_ID = {t["abbreviation"]: t["id"] for t in teams.get_teams()}
TEAM_IDS = sorted(TEAM_ID.values())

STATS = ["PTS", "OPP_PTS", "FGA", "FG_PCT", "FG3A", "FG3_PCT", "FTA", "FT_PCT", "OREB", "REB",
         "AST", "STL", "BLK", "TOV", "PF", "PLUS_MINUS", "POSS", "ORTG", "DRTG"]


def team_games():
    """One row per (team, game) with box stats, opponent, and season-to-date averages."""
    g = pd.read_csv(LOGS, dtype={"GAME_ID": str}, parse_dates=["GAME_DATE"])
    g["POSS"] = g.FGA - g.OREB + g.TOV + 0.44 * g.FTA  # standard possession estimate
    opp = g[["GAME_ID", "TEAM_ID", "PTS", "POSS"]].rename(
        columns={"TEAM_ID": "OPP_ID", "PTS": "OPP_PTS", "POSS": "OPP_POSS"})
    g = g.merge(opp, on="GAME_ID").query("TEAM_ID != OPP_ID")
    g["ORTG"] = 100 * g.PTS / g.POSS
    g["DRTG"] = 100 * g.OPP_PTS / g.OPP_POSS
    g = g.sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True)

    grp = g.groupby(["SEASON", "TEAM_ID"])
    # season-to-date average *before* this game (no leakage)
    n_before = grp.cumcount()
    avg = (grp[STATS].cumsum() - g[STATS]).div(n_before.replace(0, np.nan), axis=0)
    g[[f"AVG_{s}" for s in STATS]] = avg.values
    g["REST"] = grp.GAME_DATE.diff().dt.days.clip(upper=10)

    # attach opponent's season-to-date averages for each game
    opp_avg = g[["GAME_ID", "TEAM_ID"] + [f"AVG_{s}" for s in STATS]].rename(
        columns={"TEAM_ID": "OPP_ID", **{f"AVG_{s}": f"OPPAVG_{s}" for s in STATS}})
    g = g.merge(opp_avg, on=["GAME_ID", "OPP_ID"])
    g = g.sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True)

    # lagged "past game" vectors: own stats + that opponent's season averages
    past = STATS + [f"OPPAVG_{s}" for s in STATS]
    grp = g.groupby(["SEASON", "TEAM_ID"])
    lags = [grp[past].shift(k).add_prefix(f"L{k}_") for k in range(1, N_PAST + 1)]
    return pd.concat([g] + lags, axis=1), past


def build():
    """Returns (meta DataFrame, X_seq [n, 3, F], X_static [n, S], y [n])."""
    g, past = team_games()
    odds = pd.read_csv(ODDS, parse_dates=["date"]).query("regular")
    odds = odds[odds.season.isin(TRAIN + VAL + TEST)].copy()
    for side in ("home", "away"):
        odds[f"{side}_id"] = odds[side].map(lambda c: TEAM_ID[CODE_FIX.get(c, c.upper())])

    lag_cols = [f"L{k}_{c}" for k in range(N_PAST, 0, -1) for c in past]  # oldest -> newest
    keep = ["GAME_DATE", "TEAM_ID", "REST"] + [f"AVG_{s}" for s in STATS] + lag_cols
    df = (odds
          .merge(g[keep].add_prefix("H_"), left_on=["date", "home_id"], right_on=["H_GAME_DATE", "H_TEAM_ID"])
          .merge(g[keep].add_prefix("A_"), left_on=["date", "away_id"], right_on=["A_GAME_DATE", "A_TEAM_ID"]))
    df = df.dropna(subset=[f"H_{c}" for c in lag_cols] + [f"A_{c}" for c in lag_cols]).reset_index(drop=True)

    n, f = len(df), len(past)
    seq = np.concatenate([df[[f"H_{c}" for c in lag_cols]].to_numpy().reshape(n, N_PAST, f),
                          df[[f"A_{c}" for c in lag_cols]].to_numpy().reshape(n, N_PAST, f)], axis=2)
    onehot = lambda ids: (ids.to_numpy()[:, None] == np.array(TEAM_IDS)[None, :]).astype(float)
    static = np.hstack([df[["H_REST", "A_REST"]].to_numpy(),
                        df[[f"H_AVG_{s}" for s in STATS] + [f"A_AVG_{s}" for s in STATS]].to_numpy(),
                        onehot(df.home_id), onehot(df.away_id)])

    meta = df[["season", "date", "home", "away", "home_id", "away_id", "score_home", "score_away", "total"]].copy()
    meta = meta.rename(columns={"total": "line"})
    meta["actual"] = meta.score_home + meta.score_away
    return meta, seq.astype(np.float32), static.astype(np.float32), meta.actual.to_numpy(np.float32)


def flat(seq, static):
    """Flattened input for RF / MLP (paper: 'flattened into 1524 features')."""
    return np.hstack([seq.reshape(len(seq), -1), static])


if __name__ == "__main__":
    meta, seq, static, y = build()
    print(meta.season.value_counts().sort_index().to_dict())
    print("seq", seq.shape, "static", static.shape, "flat", flat(seq, static).shape)
    assert not np.isnan(seq).any() and not np.isnan(static).any()
    print("book line MSE (test):", ((meta.line - meta.actual)[meta.season.isin(TEST)] ** 2).mean())
