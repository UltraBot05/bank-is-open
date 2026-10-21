# The Bank is Open: AI in Sports Gambling

UE24CS352A Machine Learning mini-project (Section A, Batch 7, Problem Statement 15).

| Member | SRN |
|---|---|
| Abhigyan Dutta | PES2UG24CS019 |
| Ahan Charan | PES2UG24CS037 |

This project re-implements the Stanford CS229 project *"The Bank is Open: AI in Sports Gambling"*
(Bucquet & Sarukkai, 2018; see `docs/reference_report.pdf`). The goal is to predict the **total points scored in an NBA game**
(the Over/Under) and to check whether the models can beat the sportsbook's O/U line.

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

The data is already in `data/`, so the next step is optional.

- `data/nba_2008-2026.csv`: scores and closing betting lines for every game, from Kaggle
  ([NBA Betting Data](https://www.kaggle.com/datasets/cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024)).
- `data/gamelogs.csv`: team box scores from stats.nba.com. To re-download them, run `python fetch_stats.py`.

## Run

```bash
python features.py      # builds the dataset and prints shapes plus the book-line MSE (sanity check)
python evaluate.py      # trains all models (about 3 min on CPU) and writes results/
streamlit run app.py    # interactive demo at http://localhost:8501
```

Self-check for the collaborative-filtering code: `python baselines.py` prints `ok`.

Step-by-step version: open `walkthrough.ipynb` (Jupyter or VS Code) and run all cells. It imports the same `.py` files
and shows each step's output: the raw data, the 328 features, every model, and the betting results (about 1 min).

## Approach

- **Split:** same as the paper. Train on 2012-13 to 2015-16 (4,659 games), validate on 2016-17 (1,165), test on 2017-18 (1,165).
- **Features** (`features.py`): for both teams, the **last 3 games**. Each past game contributes 19 box-score stats
  (points for and against, shooting, rebounds, assists, turnovers, plus/minus, possessions, offensive and defensive rating)
  and the **season-to-date averages of that game's opponent**, which accounts for opponent strength.
  On top of that come static features: days of rest, each team's season-to-date averages and one-hot team identity.
  Everything is computed only from games played *before* the game being predicted, so there is no leakage.
  The sportsbook line is **not** a feature; it is used only for evaluation.
- **Models:**
  - `baselines.py`: Random Forest, and Collaborative Filtering. Collaborative Filtering is a biased matrix factorization
    of the home × away "total points" matrix, built from the last *k* days of games, with *k* tuned on validation.
  - `neural.py`: an MLP (input → 500 → 100 → 20 → 1, ReLU, dropout) and an LSTM over the 3 past games (hidden size 20)
    followed by a fully connected layer. Both are trained with Adam on MSE and early-stopped on validation MSE.
  - Extension (the paper's "future work"): the MLP with the book line added as an input feature.
- **Metrics** (`evaluate.py`):
  - MSE against the actual total, compared with the book line's MSE.
  - O/U hit rate: bet OVER if the prediction is above the line, otherwise UNDER.
  - ROI at standard -110 odds, where break-even is a **52.4%** hit rate.

## Results (test season 2017-18)

| Model | Test MSE | O/U hit % | ROI % |
|---|---|---|---|
| Guess the training average (bets UNDER on 90% of games) | 526.0 | 51.6 | -1.5 |
| Random Forest | 350.0 | 50.3 | -4.0 |
| Collaborative Filtering (4-day window) | 437.6 | 49.2 | -6.1 |
| Neural Network | 347.1 | 49.8 | -5.0 |
| LSTM | 350.3 | 49.0 | -6.5 |
| Neural Network + line (extension) | **341.2** | 50.2 | -4.1 |
| **Sportsbook O/U line** | **321.3** | | |

The paper reports 369.8 for its best model and 320.7 for the book line. Our models get closer to the book than the paper's did,
but **no model beats the line**. Every hit rate is within about ±2.9% of 50%, which is the 95% confidence interval for
1,151 bets, so none is significantly better than a coin flip. All of them stay below the 52.4% needed to profit.
The full table is in `results/metrics.csv`, and the plots are in `results/`.

## Repository layout

```
fetch_stats.py   download team box scores (nba_api)
features.py      dataset + feature engineering
baselines.py     Random Forest, Collaborative Filtering
neural.py        MLP, LSTM, training loop
evaluate.py      train everything, metrics table, plots -> results/
app.py           Streamlit demo
walkthrough.ipynb  the whole pipeline step by step, with outputs
data/            input CSVs
results/         metrics, test-set predictions, plots
docs/            assignment guidelines, reference paper/poster, our write-up and slides
```

## Contributions

| Abhigyan Dutta | Ahan Charan |
|---|---|
| Data collection (`fetch_stats.py`), feature engineering (`features.py`) | Baselines: Random Forest and Collaborative Filtering (`baselines.py`) |
| Neural Network and LSTM (`neural.py`) | Evaluation, betting metrics and plots (`evaluate.py`) |
| Demo app (`app.py`), README | Write-up and slides |
