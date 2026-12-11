# 🏀 Rating NBA Teams with Optimization

CMSE 831 final project · **Aditya Sudarsan Anand**

One strength number per NBA team, fitted from the 2025–26 regular season with five optimization methods, then used to predict games. The project comes with an interactive Streamlit app.

## What's inside

| Part | Model | Optimization method |
|---|---|---|
| 1 | Massey ratings (least squares on point margins) | Linear conjugate gradient |
| 2 | Bradley–Terry ratings (logistic model on wins) | Nonlinear CG (Polak–Ribière, Fletcher–Reeves) vs BFGS |
| 3 | Bradley–Terry with Σθ = 0 | `trust-constr` with a constraint, Lagrange multiplier |
| 4 | L1 ratings (robust to blowouts) | Linear programming (`linprog`, HiGHS) |
| 5 | Team order with the fewest upsets | Simulated annealing |

## Results (fit on the first 820 games, test on the last 410)

| Model | Test accuracy |
|---|---|
| Home team always wins | 57.3% |
| Massey (linear CG) | 73.9% |
| L1 ratings (LP) | 73.4% |
| **Bradley–Terry (nonlinear CG)** | **74.9%** |
| Simulated annealing order | 74.1% |

- Linear CG solves the Massey system in 12 iterations (matrix size 31). Home-court advantage is about 1.55 points.
- Polak–Ribière needs 14 iterations, Fletcher–Reeves 16, BFGS 44.
- The Lagrange multiplier of the Σθ = 0 constraint is ≈ 0, because the constraint only fixes a free shift.
- Simulated annealing finds orders with about 230 upsets, compared with 256 for the Bradley–Terry order.

## The app

- **Ratings**: all teams under each model
- **Optimizers**: iterations, timing and convergence of every method
- **Simulated annealing**: watch the search, change the number of iterations and runs
- **Predictions**: accuracy on the games the models did not see
- **Matchup**: pick any two teams and get a win probability and expected margin

Use the sidebar to change how many games are used for fitting; everything re-runs.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose the repository and branch, and set the main file to `app.py`.
4. Click **Deploy**.

## Project structure

```
├── app.py                     Streamlit app
├── nba_ratings/models.py      Optimization methods and models
├── data/nba_games_2025_26.csv 2025–26 regular-season results (1,230 games)
├── notebooks/NBA_Team_Ratings.ipynb  Full analysis notebook
├── requirements.txt
└── .streamlit/config.toml     App theme
```

## Data

2025–26 NBA regular-season game results from Basketball-Reference, as collected in the public GitHub repository [akazachk/tanking](https://github.com/akazachk/tanking). Columns: `date, home, away, home_pts, away_pts, neutral`.
