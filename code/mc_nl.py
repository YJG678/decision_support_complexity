"""Monte Carlo for the exponential delay penalty (constant SNR rho=1)."""
import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # run from the script folder
_os.makedirs("results", exist_ok=True); _os.makedirs("output", exist_ok=True)
import json, numpy as np
lam, rho, c = 0.05, 1.0, 0.05
d = json.load(open("results/nonlinear.json"))
betas = [float(b) for b in d]
N, dt, T = 40000, 0.005, 600.0
rng = np.random.default_rng(11)
theta = rng.exponential(1 / lam, N)
q = 1 - np.exp(-lam * dt)
A = np.zeros(N); Ab = {b: np.zeros(N) for b in betas}
tau = np.full((N, len(betas)), np.nan)
act = np.arange(N); n = 0
bnd = {b: (np.array(d[str(b)]["r"]), np.where(np.isnan(np.array(d[str(b)]["yb"], float)), 50.0,
                                                np.array(d[str(b)]["yb"], float))) for b in betas}
while act.size and n * dt < T:
    t = n * dt
    Phi = (A[act] + q) / (1 - q)
    y = np.log(np.maximum(Phi, 1e-300))
    for k, b in enumerate(betas):
        Pb = (Ab[b][act] * np.exp(b * dt) + q) / (1 - q)
        r = np.log(np.maximum(Pb, 1e-300)) - y
        rr, yb = bnd[b]
        lev = np.interp(r, rr, yb) if len(rr) > 1 else yb[0]
        hit = (y >= lev) & np.isnan(tau[act, k])
        tau[act[hit], k] = t
    done = ~np.isnan(tau[act]).any(1)
    act = act[~done]
    if not act.size: break
    dX = rho * (theta[act] <= t) * dt + np.sqrt(dt) * rng.standard_normal(act.size)
    LR = np.exp(rho * dX - 0.5 * rho ** 2 * dt)
    A[act] = (A[act] + q) / (1 - q) * LR
    for b in betas:
        Ab[b][act] = (Ab[b][act] * np.exp(b * dt) + q) / (1 - q) * LR
    n += 1
out = {"unfinished": int(np.isnan(tau).sum())}
delay = np.maximum(tau - theta[:, None], 0)
fa = tau < theta[:, None]
for k, b in enumerate(betas):
    g = (lambda u: u) if b == 0 else (lambda u, b=b: np.expm1(b * u) / b)
    L = fa[:, k] + c * g(delay[:, k])
    L0 = fa[:, 0] + c * g(delay[:, 0])          # linear-optimal rule under penalty g_beta
    out[str(b)] = dict(V_pde=d[str(b)]["V0"], risk=float(L.mean()), se=float(L.std() / np.sqrt(N)),
                       PFA=float(fa[:, k].mean()), Eg=float(g(delay[:, k]).mean()),
                       EDD=float(delay[:, k].mean()), Etau=float(tau[:, k].mean()),
                       risk_linrule=float(L0.mean()), d_linrule=float((L0 - L).mean()),
                       d_linrule_se=float((L0 - L).std() / np.sqrt(N)))
    print(b, out[str(b)])
out["pathwise"] = [float((tau[:, k + 1] <= tau[:, k] + 1e-12).mean()) for k in range(len(betas) - 1)]
print("pathwise", out["pathwise"])
json.dump(out, open("results/mc_nl.json", "w"))
