import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, line_search, linprog, minimize


def load_games(path):
    return pd.read_csv(path)


def team_index(games):
    teams = sorted(set(games.home) | set(games.away))
    return teams, {t: i for i, t in enumerate(teams)}


def design(games, idx):
    nT = len(idx)
    X = np.zeros((len(games), nT + 1))
    rows = np.arange(len(games))
    X[rows, games.home.map(idx).values] = 1
    X[rows, games.away.map(idx).values] = -1
    X[:, nT] = 1 - games.neutral.values
    margin = (games.home_pts - games.away_pts).values.astype(float)
    return X, margin


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def solve_CG(A, b, x0, rtol=1e-10, max_iter=5000):
    x = np.array(x0, dtype=float)
    r = b - A @ x
    p = r.copy()
    rr = r @ r
    tol = rtol * np.linalg.norm(b)
    for k in range(max_iter):
        if np.sqrt(rr) <= tol:
            return x, k
        Ap = A @ p
        alpha = rr / (p @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rr_new = r @ r
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x, max_iter


def optimize_cg(fun, grad, x0, tol=1e-6, FR=False, max_iter=5000):
    x = np.array(x0, dtype=float)
    g = grad(x)
    p = -g
    path = [x.copy()]
    for k in range(max_iter):
        if np.linalg.norm(g) < tol:
            return x, k, path
        if g @ p >= 0:
            p = -g
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alpha = line_search(fun, grad, x, p, gfk=g, c2=0.1)[0]
            if alpha is None:
                p = -g
                alpha = line_search(fun, grad, x, p, gfk=g, c2=0.1)[0]
        if alpha is None:
            return x, k, path
        x = x + alpha * p
        g_new = grad(x)
        if FR:
            beta = (g_new @ g_new) / (g @ g)
        else:
            beta = max(0.0, g_new @ (g_new - g) / (g @ g))
        p = -g_new + beta * p
        g = g_new
        path.append(x.copy())
    return x, max_iter, path


def center(beta, nT):
    beta = beta.copy()
    beta[:nT] -= beta[:nT].mean()
    return beta


def massey(X, margin):
    nT = X.shape[1] - 1
    E = np.zeros((nT + 1, nT + 1))
    E[:nT, :nT] = 1
    A = X.T @ X + E
    b = X.T @ margin
    t0 = time.perf_counter()
    beta, it = solve_CG(A, b, np.zeros(nT + 1))
    return {
        "beta": beta,
        "iterations": it,
        "time": time.perf_counter() - t0,
        "error_vs_numpy": float(np.linalg.norm(beta - np.linalg.solve(A, b))),
    }


def bt_functions(X, margin):
    win = np.sign(margin)
    n = len(win)

    def fun(beta):
        return np.mean(np.logaddexp(0, -win * (X @ beta)))

    def grad(beta):
        return X.T @ (-win * sigmoid(-win * (X @ beta))) / n

    def hess(beta):
        p = sigmoid(X @ beta)
        return (X.T * (p * (1 - p))) @ X / n

    return fun, grad, hess


def bradley_terry(X, margin, tol=1e-6):
    nT = X.shape[1] - 1
    fun, grad, _ = bt_functions(X, margin)
    x0 = np.zeros(nT + 1)
    out = {}
    for name, FR in [("NCG Polak-Ribiere", False), ("NCG Fletcher-Reeves", True)]:
        t0 = time.perf_counter()
        xm, it, path = optimize_cg(fun, grad, x0, tol=tol, FR=FR)
        out[name] = {
            "beta": center(xm, nT),
            "iterations": it,
            "time": time.perf_counter() - t0,
            "grad_norms": [float(np.linalg.norm(grad(x))) for x in path],
        }
    path = [x0.copy()]
    t0 = time.perf_counter()
    res = minimize(fun, x0, jac=grad, method="BFGS", options={"gtol": tol},
                   callback=lambda xk: path.append(xk.copy()))
    out["BFGS"] = {
        "beta": center(res.x, nT),
        "iterations": int(res.nit),
        "time": time.perf_counter() - t0,
        "grad_norms": [float(np.linalg.norm(grad(x))) for x in path],
    }
    for v in out.values():
        v["f"] = float(fun(v["beta"]))
    return out


def bradley_terry_constrained(X, margin):
    nT = X.shape[1] - 1
    fun, grad, hess = bt_functions(X, margin)
    a = np.r_[np.ones(nT), 0]
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(fun, np.zeros(nT + 1), jac=grad, hess=hess, method="trust-constr",
                       constraints=[LinearConstraint(a.reshape(1, -1), 0, 0)],
                       options={"gtol": 1e-8})
    return {
        "beta": res.x,
        "iterations": int(res.nit),
        "time": time.perf_counter() - t0,
        "lambda": float(res.v[0][0]),
        "f": float(res.fun),
    }


def l1_ratings(X, margin):
    n, p = X.shape
    nT = p - 1
    c = np.r_[np.zeros(p), np.ones(n)]
    A_ub = np.block([[X, -np.eye(n)], [-X, -np.eye(n)]])
    b_ub = np.r_[margin, -margin]
    A_eq = np.r_[np.ones(nT), 0, np.zeros(n)].reshape(1, -1)
    bounds = [(None, None)] * p + [(0, None)] * n
    t0 = time.perf_counter()
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[0], bounds=bounds, method="highs")
    return {"beta": res.x[:p], "variables": len(c), "time": time.perf_counter() - t0}


def winners_losers(games, idx):
    home = games.home.map(idx).values
    away = games.away.map(idx).values
    home_won = (games.home_pts > games.away_pts).values
    return np.where(home_won, home, away), np.where(home_won, away, home)


def count_upsets(pos, w_idx, l_idx):
    return int(np.sum(pos[w_idx] > pos[l_idx]))


def anneal_ranking(w_idx, l_idx, nT, N=40000, temperature0=3.0, seed=0, record_every=200):
    rng = np.random.default_rng(seed)
    pos = rng.permutation(nT)
    f = count_upsets(pos, w_idx, l_idx)
    start = f
    best_pos, best_f = pos.copy(), f
    accepted = 0
    trace = [(0, f)]
    for i in range(N):
        T = temperature0 * np.log(2) / np.log(i + 2)
        a, b = rng.choice(nT, 2, replace=False)
        new = pos.copy()
        new[a], new[b] = new[b], new[a]
        f_new = count_upsets(new, w_idx, l_idx)
        if f_new <= f or rng.random() < np.exp(-(f_new - f) / T):
            pos, f = new, f_new
            accepted += 1
            if f < best_f:
                best_pos, best_f = pos.copy(), f
        if (i + 1) % record_every == 0:
            trace.append((i + 1, f))
    return {"pos": best_pos, "upsets": best_f, "start": start,
            "acceptance": accepted / N, "trace": trace}


def rank_positions(ratings):
    return np.argsort(np.argsort(-ratings))
