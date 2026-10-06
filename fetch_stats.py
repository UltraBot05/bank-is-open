"""Download per-team regular-season box scores from stats.nba.com (via nba_api).

One request per season; result is cached to data/gamelogs.csv so this only
needs to run once. Usage: python fetch_stats.py
"""
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

SEASONS = ["2012-13", "2013-14", "2014-15", "2015-16", "2016-17", "2017-18"]
OUT = Path("data/gamelogs.csv")


def main():
    frames = []
    for s in SEASONS:
        print("fetching", s)
        df = leaguegamelog.LeagueGameLog(season=s, timeout=60).get_data_frames()[0]
        df["SEASON"] = int(s[:4]) + 1  # 2017-18 -> 2018, matches the odds CSV
        frames.append(df)
        time.sleep(1)  # be polite to stats.nba.com
    pd.concat(frames).to_csv(OUT, index=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
