"""Exponential delay penalty g(u) = (e^{beta u}-1)/beta, constant SNR rho.

State (y, r): y = log Phi (Shiryaev log-odds), r = log(Phi^beta / Phi) >= 0,
Phi^beta_t = E[e^{beta(t-theta)} 1{theta<=t} | F_t] / P(theta > t | F_t).
    dy = [lam(1+e^{-y}) + rho^2(pi - 1/2)] dt + rho dB,
    dr = [beta + lam e^{-y}(e^{-r} - 1)] dt          (bounded variation).
Running cost c * Psi = c * e^{y+r}/(1+e^y), terminal cost 1/(1+e^y).
Diffusion only in y: central differences in y where monotone, upwind otherwise;
upwind in r.  Howard iteration as in qdsolver."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla

def solve_exp(beta, c=0.05, lam=0.05, rho=1.0, hy=0.02, hr=0.02, ylim=(-12.0, 7.0),
              rmax=5.0, init=None, maxit=200):
    y = np.arange(ylim[0], ylim[1] + hy / 2, hy)
    r = np.arange(0.0, rmax + hr / 2, hr) if beta > 0 else np.array([0.0])
    nY, nR = len(y), len(r)
    Y, Rr = np.meshgrid(y, r, indexing="ij")       # (nY, nR)
    PI = 1 / (1 + np.exp(-Y))
    G = 1 - PI
    f = c * np.exp(Y + Rr) / (1 + np.exp(Y))
    a = 0.5 * rho ** 2 / hy ** 2
    by = lam * (1 + np.exp(-Y)) + rho ** 2 * (PI - 0.5)
    br = beta + lam * np.exp(-Y) * (np.exp(-Rr) - 1)
    up = a + by / (2 * hy); lo = a - by / (2 * hy)
    bad = (up < 0) | (lo < 0)
    up = np.where(bad, a + np.maximum(by, 0) / hy, up)
    lo = np.where(bad, a + np.maximum(-by, 0) / hy, lo)
    idx = lambda i, k: i * nR + k
    I_, K_ = np.meshgrid(np.arange(nY), np.arange(nR), indexing="ij")
    rows, cols, vals = [], [], []
    def add(m, ii, kk, w):
        rr = idx(I_[m], K_[m]); cc = idx(ii, kk)
        rows.extend([rr, rr]); cols.extend([cc, rr]); vals.extend([-w, w])
    inner = I_ < nY - 1
    m = inner; add(m, I_[m] + 1, K_[m], up[m])
    m = inner & (I_ > 0); add(m, I_[m] - 1, K_[m], lo[m])
    if nR > 1:
        m = inner & (K_ < nR - 1); add(m, I_[m], K_[m] + 1, (np.maximum(br, 0) / hr)[m])
        m = inner & (K_ > 0); add(m, I_[m], K_[m] - 1, (np.maximum(-br, 0) / hr)[m])
    N = nY * nR
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    A.sum_duplicates()
    fv, Gv = f.ravel(), G.ravel()
    dirich = (I_ == nY - 1).ravel()
    stop = dirich.copy()
    if init is not None:
        yb0 = np.interp(r, init[0], init[1]); stop |= (Y >= yb0[None, :]).ravel()
    Id = sp.identity(N, format="csr")
    for it in range(maxit):
        M = (sp.diags((~stop).astype(float)) @ A + sp.diags(stop.astype(float))).tocsc()
        V = spla.spsolve(M, np.where(stop, Gv, fv))
        ns = ((V - Gv) >= (A @ V - fv)) | dirich
        if np.array_equal(ns, stop) and it > 0: break
        stop = ns
    V = V.reshape(nY, nR); stop = stop.reshape(nY, nR)
    # boundary in y for each r (with sqrt(G-V) refinement)
    yb = np.full(nR, np.nan); one = np.ones(nR, bool)
    for k in range(nR):
        s = stop[:-1, k]
        if not s.any(): continue
        j = np.argmax(s); one[k] = s[j:].all()
        g1 = np.sqrt(max(G[j-1, k] - V[j-1, k], 0)); g2 = np.sqrt(max(G[j-2, k] - V[j-2, k], 0))
        yb[k] = y[j-1] + hy * g1 / (g2 - g1) if g2 > g1 > 0 else y[j]
        yb[k] = min(max(yb[k], y[j-1]), y[j])
    res = np.max(np.abs(np.maximum((A @ V.ravel() - fv)[~dirich], (V.ravel() - Gv)[~dirich])))
    return dict(y=y, r=r, V=V, stop=stop, yb=yb, one_sided=bool(one.all()), iters=it + 1, residual=res)

if __name__ == "__main__":
    import json, time, os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    out = {}
    for beta in [0.0, 0.1, 0.2, 0.4]:
        t = time.time()
        s = solve_exp(beta)
        out[str(beta)] = dict(r=s["r"].tolist(), yb=s["yb"].tolist(), one=s["one_sided"],
                              V0=float(s["V"][0, 0]), iters=s["iters"], res=s["residual"])
        print(beta, s["iters"], f"{s['residual']:.1e}", s["one_sided"], f"V0={s['V'][0,0]:.5f}",
              "p_b(r=0)=%.4f" % (1 / (1 + np.exp(-s["yb"][0]))), f"{time.time()-t:.1f}s", flush=True)
    json.dump(out, open("results/nonlinear.json", "w"))
