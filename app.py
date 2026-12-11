from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from nba_ratings import models as m

DATA = Path(__file__).parent / "data" / "nba_games_2025_26.csv"
ORANGE, INK, TEAL, GREY = "#E8702A", "#1F2433", "#2A9D8F", "#9AA1B0"

st.set_page_config(page_title="NBA Team Ratings", page_icon="🏀", layout="wide")


@st.cache_data
def load():
    games = m.load_games(DATA)
    teams, idx = m.team_index(games)
    return games, teams, idx


@st.cache_data
def fit_all(n_train):
    games, teams, idx = load()
    train, test = games.iloc[:n_train], games.iloc[n_train:]
    X, margin = m.design(train, idx)
    Xt, margin_t = m.design(test, idx)
    return {
        "train": train, "test": test, "X": X, "margin": margin, "Xt": Xt, "margin_t": margin_t,
        "massey": m.massey(X, margin),
        "bt": m.bradley_terry(X, margin),
        "tc": m.bradley_terry_constrained(X, margin),
        "l1": m.l1_ratings(X, margin),
    }


@st.cache_data
def run_annealing(n_train, N, runs):
    games, teams, idx = load()
    train = games.iloc[:n_train]
    w, l = m.winners_losers(train, idx)
    return [m.anneal_ranking(w, l, len(teams), N=N, seed=s) for s in range(runs)]


@st.cache_data
def fit_full_season():
    games, teams, idx = load()
    X, margin = m.design(games, idx)
    return m.massey(X, margin)["beta"], m.bradley_terry(X, margin)["NCG Polak-Ribiere"]["beta"]


games, teams, idx = load()
nT = len(teams)

with st.sidebar:
    st.header("Settings")
    n_train = st.slider("Games used for fitting", 600, 1100, 820, 10,
                        help="Games are split by date. The rest of the season is used to test predictions.")
    st.subheader("Simulated annealing")
    sa_iters = st.select_slider("Iterations per run", [5000, 10000, 20000, 40000], value=20000)
    sa_runs = st.slider("Number of runs", 1, 5, 3)
    st.divider()
    st.caption("Data: 2025–26 NBA regular season, Basketball-Reference game results.")

R = fit_all(n_train)
train, test = R["train"], R["test"]
beta_massey = R["massey"]["beta"]
beta_bt = R["bt"]["NCG Polak-Ribiere"]["beta"]
beta_l1 = R["l1"]["beta"]

st.title("🏀 Rating NBA Teams with Optimization")
st.markdown("One strength number per team, fitted from game results with five optimization methods, "
            "then used to predict the rest of the season.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Games", f"{len(games):,}")
c2.metric(f"Training games (to {train.date.iloc[-1]})", f"{len(train)}")
c3.metric("Test games", f"{len(test)}")
c4.metric("Home win rate", f"{np.mean(R['margin'] > 0):.1%}")

tab_r, tab_o, tab_sa, tab_p, tab_m, tab_a = st.tabs(
    ["Ratings", "Optimizers", "Simulated annealing", "Predictions", "Matchup", "About"])

with tab_r:
    table = pd.DataFrame({
        "Team": teams,
        "Massey (points)": beta_massey[:nT],
        "L1 (points)": beta_l1[:nT],
        "Bradley–Terry": beta_bt[:nT],
    }).sort_values("Massey (points)", ascending=False).reset_index(drop=True)
    table.index = table.index + 1
    model = st.radio("Model to plot", ["Massey (points)", "L1 (points)", "Bradley–Terry"], horizontal=True)
    left, right = st.columns([3, 2])
    with left:
        chart = alt.Chart(table).mark_bar().encode(
            x=alt.X(f"{model}:Q", title=model),
            y=alt.Y("Team:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.condition(alt.datum[model] > 0, alt.value(ORANGE), alt.value(GREY)),
            tooltip=["Team", alt.Tooltip(f"{model}:Q", format=".2f")],
        ).properties(height=720)
        st.altair_chart(chart, width="stretch")
    with right:
        st.dataframe(table.style.format(precision=2), height=720, width="stretch")
    corr = np.corrcoef([beta_massey[:nT], beta_l1[:nT], beta_bt[:nT]])
    st.caption(f"Correlation with Massey: L1 {corr[0, 1]:.3f}, Bradley–Terry {corr[0, 2]:.3f}. "
               f"Home-court advantage (Massey): {beta_massey[nT]:.2f} points.")

with tab_o:
    st.subheader("1 · Massey ratings with linear conjugate gradient")
    st.latex(r"\text{home margin} \approx r_{home} - r_{away} + h,\qquad (X^TX + \mathbf{1}\mathbf{1}^T)\,\beta = X^T m")
    a, b, c = st.columns(3)
    a.metric("CG iterations (matrix size 31)", R["massey"]["iterations"])
    b.metric("Home-court advantage", f"{beta_massey[nT]:.2f} pts")
    c.metric("Difference from NumPy", f"{R['massey']['error_vs_numpy']:.1e}")

    st.subheader("2 · Bradley–Terry with nonlinear CG vs BFGS")
    st.latex(r"P(\text{home wins}) = \sigma(\theta_{home} - \theta_{away} + h)")
    rows = [{"Method": k, "Iterations": v["iterations"], "Time (ms)": 1000 * v["time"], "f(β)": v["f"]}
            for k, v in R["bt"].items()]
    st.dataframe(pd.DataFrame(rows).style.format({"Time (ms)": "{:.1f}", "f(β)": "{:.5f}"}),
                 hide_index=True, width="stretch")
    conv = pd.DataFrame([{"Method": k, "Iteration": i, "‖∇f‖": g}
                         for k, v in R["bt"].items() for i, g in enumerate(v["grad_norms"])])
    st.altair_chart(alt.Chart(conv).mark_line(strokeWidth=2.5).encode(
        x="Iteration:Q",
        y=alt.Y("‖∇f‖:Q", scale=alt.Scale(type="log")),
        color=alt.Color("Method:N", scale=alt.Scale(range=[ORANGE, "#F4B183", INK])),
        tooltip=["Method", "Iteration", alt.Tooltip("‖∇f‖:Q", format=".2e")],
    ).properties(height=320, title="Convergence"), width="stretch")

    st.subheader("3 · Adding Σθ = 0 with trust-constr")
    st.latex(r"\mathcal{L}(\beta,\lambda) = f(\beta) + \lambda \sum_i \theta_i")
    a, b, c = st.columns(3)
    a.metric("Iterations", R["tc"]["iterations"])
    b.metric("Lagrange multiplier λ", f"{R['tc']['lambda']:.1e}")
    c.metric("Difference from NCG", f"{np.linalg.norm(R['tc']['beta'] - beta_bt):.1e}")
    st.caption("λ ≈ 0 because the constraint only picks one of many equally good shifts of the ratings.")

    st.subheader("4 · Robust L1 ratings with linear programming")
    st.latex(r"\min_\beta \sum_g \left| m_g - x_g^T\beta \right|")
    mae_l1 = np.mean(np.abs(R["margin"] - R["X"] @ beta_l1))
    mae_ls = np.mean(np.abs(R["margin"] - R["X"] @ beta_massey))
    a, b, c = st.columns(3)
    a.metric("LP variables", R["l1"]["variables"])
    b.metric("Avg. absolute error, L1", f"{mae_l1:.2f} pts")
    c.metric("Avg. absolute error, Massey", f"{mae_ls:.2f} pts")

with tab_sa:
    st.markdown("An **upset** is a game where the lower-ranked team wins. Simulated annealing searches the "
                "30! ≈ 2.7×10³² team orders for the one with the fewest upsets: swap two teams, accept worse "
                "orders sometimes, and cool down with a log schedule.")
    with st.spinner("Running simulated annealing..."):
        sa = run_annealing(n_train, sa_iters, sa_runs)
    w, l = m.winners_losers(train, idx)
    bt_upsets = m.count_upsets(m.rank_positions(beta_bt[:nT]), w, l)
    best = min(sa, key=lambda r: r["upsets"])
    a, b, c = st.columns(3)
    a.metric("Best SA order", f"{best['upsets']} upsets")
    b.metric("Bradley–Terry order", f"{bt_upsets} upsets")
    c.metric("Acceptance rate (best run)", f"{best['acceptance']:.1%}")
    trace = pd.DataFrame([{"Run": f"run {k}", "Iteration": i, "Upsets": f}
                          for k, r in enumerate(sa) for i, f in r["trace"]])
    line = alt.Chart(trace).mark_line().encode(x="Iteration:Q", y=alt.Y("Upsets:Q", scale=alt.Scale(zero=False)),
                                               color=alt.Color("Run:N", scale=alt.Scale(scheme="oranges")))
    rule = alt.Chart(pd.DataFrame({"y": [bt_upsets]})).mark_rule(color=INK, strokeDash=[6, 4]).encode(y=alt.Y("y:Q", title="Upsets"))
    st.altair_chart((line + rule).properties(height=380, title="Upsets during the search (dashed: Bradley–Terry order)"),
                    width="stretch")
    order = pd.DataFrame({"Rank": best["pos"] + 1, "Team": teams}).sort_values("Rank").set_index("Rank")
    st.dataframe(order.T, width="stretch")

with tab_p:
    hw = test.home.map(idx).values
    aw = test.away.map(idx).values
    home_won = R["margin_t"] > 0
    acc = lambda beta: float(np.mean((R["Xt"] @ beta > 0) == home_won))
    sa_pos = best["pos"]
    res = pd.DataFrame({
        "Model": ["Home team always wins", "Massey (linear CG)", "L1 ratings (LP)", "Bradley–Terry (NCG)", "SA order"],
        "Accuracy": [float(np.mean(home_won)), acc(beta_massey), acc(beta_l1), acc(beta_bt),
                     float(np.mean((sa_pos[hw] < sa_pos[aw]) == home_won))],
    })
    best_model = res.Accuracy.idxmax()
    res["Best"] = res.index == best_model
    st.altair_chart(alt.Chart(res).mark_bar().encode(
        x=alt.X("Model:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Accuracy:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.4, 0.85])),
        color=alt.condition(alt.datum.Best, alt.value(ORANGE), alt.value(GREY)),
        tooltip=["Model", alt.Tooltip("Accuracy:Q", format=".1%")],
    ).properties(height=380, title=f"Accuracy on the last {len(test)} games"), width="stretch")
    p_bt = m.sigmoid(R["Xt"] @ beta_bt)
    logloss = float(np.mean(-np.log(np.where(home_won, p_bt, 1 - p_bt))))
    st.caption(f"Bradley–Terry log-loss on test games: {logloss:.3f} (a coin flip gives {np.log(2):.3f}).")

with tab_m:
    st.markdown("Ratings fitted on the **full** 2025–26 regular season.")
    full_massey, full_bt = fit_full_season()
    a, b = st.columns(2)
    home = a.selectbox("Home team", teams, index=teams.index("OKC"))
    away = b.selectbox("Away team", teams, index=teams.index("DET"))
    if home == away:
        st.info("Pick two different teams.")
    else:
        i, j = idx[home], idx[away]
        p_home = float(m.sigmoid(full_bt[i] - full_bt[j] + full_bt[nT]))
        spread = float(full_massey[i] - full_massey[j] + full_massey[nT])
        a, b, c = st.columns(3)
        a.metric(f"{home} win probability", f"{p_home:.0%}")
        b.metric(f"{away} win probability", f"{1 - p_home:.0%}")
        c.metric("Expected margin", f"{home} by {spread:.1f}" if spread >= 0 else f"{away} by {-spread:.1f}")
        played = games[((games.home == home) & (games.away == away)) | ((games.home == away) & (games.away == home))]
        if len(played):
            st.caption("Games between these teams this season")
            st.dataframe(played[["date", "home", "home_pts", "away", "away_pts"]], hide_index=True,
                         width="stretch")

with tab_a:
    st.markdown("""
**CMSE 831 final project · Aditya Sudarsan Anand**

| Part | Model | Course method |
|---|---|---|
| 1 | Massey ratings (least squares on point margins) | Linear conjugate gradient |
| 2 | Bradley–Terry ratings (logistic model on wins) | Nonlinear CG (Polak–Ribière, Fletcher–Reeves) vs BFGS |
| 3 | Bradley–Terry with Σθ = 0 | `trust-constr` with a constraint, Lagrange multiplier |
| 4 | L1 ratings (robust to blowouts) | Linear programming |
| 5 | Team order with the fewest upsets | Simulated annealing |

Data: 2025–26 NBA regular season (1,230 games), Basketball-Reference results collected in the public GitHub repo `akazachk/tanking`.
""")
