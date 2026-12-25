"""Value of state augmentation (Monte Carlo, common paths).
Rules compared for given model and c:
  pde   : state-dependent boundary b_c(x) on the correct posterior
  scal  : best scalar threshold on the correct posterior (split-sample tuned)
  mis   : best scalar threshold on a misspecified constant-SNR posterior
          (SNR rho_bar = theta(0)), split-sample tuned
  hi    : constant threshold p*(theta_hi) (Theorem: guaranteed alarm level)
"""
import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # run from the script folder
_os.makedirs("results", exist_ok=True); _os.makedirs("output", exist_ok=True)
import json, sys, numpy as np
from qdsolver import SNR, solve, boundary
from exact1d import pstar

def run(model, tag, cs, lam=0.05, h=0.02, x0=0.0, N=24000, dt=0.005, T=600.0, seed=7):
    rho_bar = float(model.theta(np.array(0.0)))
    bnd, Vpde = {}, {}
    init = None
    for c in cs:
        for hh in ([0.08, 0.04, h] if init is None else [h]):
            s = solve(model, lam=lam, c=c, h=hh, ylim=(-12.0, 7.0), init=init)
            yb, one = boundary(s)
            init = (s["x"], np.minimum(np.where(np.isnan(yb), 7.0, yb), 7.0))
        yb = np.where(np.isnan(yb), 20.0, yb)
        bnd[c] = (s["x"], yb); init = (s["x"], np.minimum(yb, 7.0))
        Vpde[c] = float(np.interp(x0, s["x"], s["V"][:, 0]))
        print(tag, c, "one-sided", one.all(), flush=True)
    ylev = np.linspace(-1.0, 6.0, 43)
    rng = np.random.default_rng(seed)
    theta = rng.exponential(1 / lam, N)
    q = 1 - np.exp(-lam * dt)
    X = np.full(N, x0); A = np.zeros(N); Am = np.zeros(N)
    K = len(cs) + 2 * len(ylev)
    tau = np.full((N, K), np.nan)
    act = np.arange(N); n = 0
    while act.size and n * dt < T:
        t = n * dt
        y = np.log(np.maximum((A[act] + q) / (1 - q), 1e-300))
        ym = np.log(np.maximum((Am[act] + q) / (1 - q), 1e-300))
        xa = X[act]
        hits = [y >= np.interp(xa, *bnd[c]) for c in cs]
        hits += list(y[None, :] >= ylev[:, None])
        hits += list(ym[None, :] >= ylev[:, None])
        H = np.array(hits).T
        sub = tau[act]
        new = H & np.isnan(sub)
        sub[new] = t
        tau[act] = sub
        done = ~np.isnan(sub).any(1)
        act = act[~done]
        if not act.size: break
        xa = X[act]; th = model.theta(xa); m0 = model.mu0(xa)
        dX = (m0 + th * (theta[act] <= t)) * dt + np.sqrt(dt) * rng.standard_normal(act.size)
        A[act] = (A[act] + q) / (1 - q) * np.exp(th * (dX - m0 * dt) - 0.5 * th ** 2 * dt)
        Am[act] = (Am[act] + q) / (1 - q) * np.exp(rho_bar * (dX - m0 * dt) - 0.5 * rho_bar ** 2 * dt)
        X[act] = xa + dX
        n += 1
    half = np.arange(N) < N // 2
    out = {}
    for k, c in enumerate(cs):
        L = (tau < theta[:, None]) + c * np.maximum(tau - theta[:, None], 0)
        nS = len(ylev)
        js = len(cs) + np.argmin(L[half][:, len(cs):len(cs) + nS].mean(0))
        jm = len(cs) + nS + np.argmin(L[half][:, len(cs) + nS:].mean(0))
        phi = pstar(c, lam, model.hi)
        jh = len(cs) + np.argmin(abs(ylev - np.log(phi / (1 - phi))))
        ev = ~half
        def stat(j):
            l = L[ev, j]
            return float(l.mean()), float(l.std() / np.sqrt(ev.sum())), float((tau[ev, j] < theta[ev]).mean()), \
                   float(np.maximum(tau[ev, j] - theta[ev], 0).mean())
        def diff(j):
            d = L[ev, j] - L[ev, k]
            return float(d.mean()), float(d.std() / np.sqrt(ev.sum()))
        out[str(c)] = dict(V_pde=Vpde[c], pde=stat(k), scal=stat(js), mis=stat(jm), hi=stat(jh),
                           d_scal=diff(js), d_mis=diff(jm), d_hi=diff(jh),
                           p_scal=float(1 / (1 + np.exp(-ylev[js - len(cs)]))),
                           p_mis=float(1 / (1 + np.exp(-ylev[jm - len(cs) - nS]))), rho_bar=rho_bar)
        o = out[str(c)]
        print(f"{tag} c={c}: V={Vpde[c]:.4f} pde={o['pde'][0]:.4f} scal={o['scal'][0]:.4f} "
              f"mis={o['mis'][0]:.4f} hi={o['hi'][0]:.4f} | d_scal={o['d_scal'][0]:.4f}±{o['d_scal'][1]:.4f} "
              f"d_mis={o['d_mis'][0]:.4f}±{o['d_mis'][1]:.4f} d_hi={o['d_hi'][0]:.4f}±{o['d_hi'][1]:.4f}", flush=True)
    return out

if __name__ == "__main__":
    which = sys.argv[1]
    cs = [0.02, 0.05, 0.1, 0.2]
    if which == "inc":
        m = SNR(lo=0.5, hi=2.0, ell=0.5, sign=-1, kappa=1.0)
    else:
        m = SNR(lo=0.5, hi=2.0, ell=0.5, sign=1, kappa=1.0)
    res = run(m, which, cs)
    json.dump(res, open(f"results/mc2_{which}.json", "w"))
