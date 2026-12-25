"""Monte Carlo operating characteristics of the alarm rules.

Euler model with step dt; the posterior odds are computed by the exact Bayes
recursion for the discretised model.  All rules are run on common paths, so
pathwise ordering of alarm times can be checked directly."""
import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # run from the script folder
_os.makedirs("results", exist_ok=True); _os.makedirs("output", exist_ok=True)
import json, sys, numpy as np
from qdsolver import SNR, p_of
from exact1d import pstar

def simulate(model, lam, rules, x0=0.0, N=20000, dt=0.005, T=400.0, seed=1, pi0=0.0):
    """rules: list of callables (y, x) -> bool alarm indicator, vectorised.
    returns tau (N, K), theta (N,)"""
    rng = np.random.default_rng(seed)
    K = len(rules)
    theta = np.where(rng.random(N) < pi0, 0.0, rng.exponential(1 / lam, N))
    q = 1 - np.exp(-lam * dt)
    X = np.full(N, x0)
    A = np.full(N, pi0 / (1 - pi0))     # odds of change before current step
    tau = np.full((N, K), np.nan)
    active = np.arange(N)
    n = 0
    while active.size and n * dt < T:
        t = n * dt
        Phi = (A[active] + q) / (1 - q)
        y = np.log(np.maximum(Phi, 1e-300))
        xa = X[active]
        for k, r in enumerate(rules):
            hit = r(y, xa) & np.isnan(tau[active, k])
            tau[active[hit], k] = t
        done = ~np.isnan(tau[active]).any(axis=1)
        active = active[~done]
        if not active.size:
            break
        xa = X[active]
        th = model.theta(xa)
        m0 = model.mu0(xa)
        post = (theta[active] <= t)
        dX = (m0 + th * post) * dt + np.sqrt(dt) * rng.standard_normal(active.size)
        ell = th * (dX - m0 * dt) - 0.5 * th ** 2 * dt
        A[active] = (A[active] + q) / (1 - q) * np.exp(ell)
        X[active] = xa + dX
        n += 1
    return tau, theta

def summarize(tau, theta, c, g=lambda d: d):
    fa = (tau < theta[:, None])
    delay = np.maximum(tau - theta[:, None], 0)
    gd = g(delay)
    risk = fa + c * gd
    N = tau.shape[0]
    res = dict(PFA=fa.mean(0), EDD=delay.mean(0), Eg=gd.mean(0), Etau=tau.mean(0),
               ADD=np.array([delay[~fa[:, k], k].mean() for k in range(tau.shape[1])]),
               risk=risk.mean(0), risk_se=risk.std(0) / np.sqrt(N))
    return res

if __name__ == "__main__":
    lam = 0.05
    model = SNR(lo=0.5, hi=2.0, ell=0.5, sign=-1, kappa=1.0)
    d = json.load(open("results/main.json"))
    cs = d["cs"]
    rules, names = [], []
    for c in cs:
        r = d["runs"][f"0.02_{c}"]
        xb, yb = np.array(r["x"]), np.array(r["yb"])
        yb = np.where(np.isnan(yb), 20.0, yb)
        rules.append(lambda y, x, xb=xb, yb=yb: y >= np.interp(x, xb, yb)); names.append(f"pde_c{c}")
    for ylev in np.linspace(-1.5, 6.0, 76):
        p = 1 / (1 + np.exp(-ylev))
        rules.append(lambda y, x, ylev=ylev: y >= ylev); names.append(f"scalar_{p:.6f}")
    x0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    tau, theta = simulate(model, lam, rules, x0=x0, N=40000, dt=0.005, T=600.0)
    np.savez_compressed(f"results/mc_x{x0}.npz", tau=tau, theta=theta, names=np.array(names))
    print("unfinished:", np.isnan(tau).sum())
