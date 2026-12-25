"""Generate all figures of the revised manuscript (PDF, vector)."""
import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # run from the script folder
_os.makedirs("results", exist_ok=True); _os.makedirs("output", exist_ok=True)
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qdsolver import SNR, p_of
from solve1d import solve1d
from exact1d import pstar

OUT = "output/"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.frameon": False, "lines.linewidth": 1.6})
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]          # ordinal blue ramp (c increasing)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]           # validated categorical slots
GRID = dict(color="#e6e6e6", linewidth=0.5)
logit = lambda p: np.log(p / (1 - p))
LAM = 0.05

# ---------------- Figure 2: constant-SNR benchmark ----------------
cs = [0.02, 0.05, 0.1, 0.2]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
for k, c in enumerate(cs):
    yn, yi, V, y = solve1d(lam=LAM, rho=1.0, c=c, h=0.01, ylim=(-12.0, 7.0))
    p = p_of(y); gap = (1 - p) - V
    m = (p > 1e-3) & (p < 0.999)
    ax[0].plot(p[m], np.maximum(gap[m], 1e-12), color=RAMP[k], label=f"$c={c}$")
    ps = pstar(c)
    ax[0].axvline(ps, color=RAMP[k], lw=0.6, ls=":")
ax[0].set_yscale("log"); ax[0].set_ylim(1e-6, 1); ax[0].set_xlim(0, 1)
ax[0].set_xlabel("posterior $p$"); ax[0].set_ylabel("$G(p)-V_c(p)$")
ax[0].set_title("(a) gap to the obstacle; dotted: $p^\\ast(c)$", fontsize=9)
ax[0].legend(loc="lower left", fontsize=8); ax[0].grid(True, **GRID)
cc = np.exp(np.linspace(np.log(0.01), np.log(5.0), 60))
ax[1].plot(cc, [pstar(c) for c in cc], color=RAMP[2], label="semi-analytic")
b1 = json.load(open("results/bench1d.json"))
cn = [float(k) for k in b1 if k != "domain_check"]
ax[1].plot(cn, [b1[str(c) if str(c) in b1 else repr(c)]["num"]["0.01"]["p"] for c in cn], "o",
           ms=4.5, mfc="white", mec="#0e3d7e", mew=1.2, label="finite differences, $h=0.01$")
ax[1].set_xscale("log"); ax[1].set_xlabel("delay cost rate $c$"); ax[1].set_ylabel("threshold $p^\\ast(c)$")
ax[1].set_title("(b) threshold decreases in $c$", fontsize=9)
ax[1].legend(fontsize=8); ax[1].grid(True, **GRID)
fig.tight_layout(); fig.savefig(OUT + "Fig2.pdf"); plt.close(fig)

# ---------------- Figure 3: state-dependent example ----------------
model = SNR(lo=0.5, hi=2.0, ell=0.5, sign=-1, kappa=1.0)
d = json.load(open("results/main.json"))
fig = plt.figure(figsize=(7.0, 5.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[0, 1]); a2 = fig.add_subplot(gs[1, :])
xx = np.linspace(-3, 5, 400)
a0.plot(xx, model.theta(xx), color=CAT[0])
from scipy.optimize import brentq
x_eq = brentq(lambda x: -x + float(model.theta(np.array(x))), 0.5, 4.0)   # post-change equilibrium
xe = [0.0, x_eq]
a0.plot(xe, model.theta(np.array(xe)), "o", ms=5, mfc="white", mec="#333333")
a0.annotate("pre-change\nmean of $X$", (0, model.theta(np.array(0.0))), xytext=(-2.8, 1.45), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#777777"))
a0.annotate("post-change\nequilibrium", (x_eq, model.theta(np.array(x_eq))), xytext=(2.6, 1.2), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#777777"))
a0.set_xlabel("system state $x$ (stress)"); a0.set_ylabel("SNR $\\vartheta(x)$")
a0.set_title("(a) state-dependent signal-to-noise ratio", fontsize=9); a0.grid(True, **GRID)
for k, c in enumerate(d["cs"]):
    r = d["runs"][f"0.02_{c}"]; x = np.array(r["x"]); p = p_of(np.array(r["yb"]))
    a1.plot(x, p, color=RAMP[k], label=f"$c={c}$")
    lo, hi = d["sandwich"][str(c)]
    a1.hlines([lo, hi], -3, 5, colors=RAMP[k], lw=0.6, linestyles=(0, (2, 2)))
a1.set_xlim(-3, 5); a1.set_ylim(0.25, 1.0)
a1.set_xlabel("system state $x$"); a1.set_ylabel("alarm boundary $b_c(x)$")
a1.set_title("(b) boundaries $b_c(x)$ and bracketing bounds", fontsize=9)
a1.legend(loc="lower right", fontsize=8, ncol=2); a1.grid(True, **GRID)
# (c) augmented state with a sample path, c = 0.05
Z = np.load("results/main_fine.npz")
xg, yg, stop = Z["x"], Z["y"], Z["stop_0.05"]
r = d["runs"]["0.02_0.05"]; xb, yb = np.array(r["x"]), np.array(r["yb"])
a2.fill_between(xb, yb, 7, color="#fde3d6", lw=0, label="stopping region $\\mathcal{D}$")
a2.fill_between(xb, -6, yb, color="#e8f1fc", lw=0, label="continuation region $\\mathcal{C}$")
a2.plot(xb, yb, color="#0e3d7e", lw=1.6, label="boundary $b_{0.05}(x)$")
rng = np.random.default_rng(3)
dt, q = 0.005, 1 - np.exp(-LAM * 0.005)
for attempt in range(200):
    th = 15.0; X = 0.0; A = 0.0; xs, ys, ts = [], [], []
    for n in range(20000):
        t = n * dt; yv = np.log(max((A + q) / (1 - q), 1e-300))
        xs.append(X); ys.append(yv); ts.append(t)
        if yv >= np.interp(X, xb, yb): break
        tv = model.theta(np.array(X)); m0 = -X
        dX = (m0 + tv * (t >= th)) * dt + np.sqrt(dt) * rng.standard_normal()
        A = (A + q) / (1 - q) * np.exp(tv * (dX - m0 * dt) - 0.5 * tv ** 2 * dt); X += dX
    if ts[-1] > th + 0.5:
        break
xs, ys, ts = np.array(xs), np.array(ys), np.array(ts)
sel = ts >= 5.0
pre, post = sel & (ts < th), ts >= th
a2.plot(xs[pre][::4], np.maximum(ys[pre][::4], -6), color="#9c9c9c", lw=0.6, label="path before change")
a2.plot(xs[post][::4], ys[post][::4], color="#222222", lw=0.7, label="path after change")
a2.plot(xs[-1], ys[-1], "o", ms=6, mfc="#f47230", mec="white", mew=1.2, label=f"alarm ($\\tau-\\theta={ts[-1]-th:.2f}$)")
a2.set_xlim(-2.5, 4.5); a2.set_ylim(-6, 6)
yt = np.array([0.01, 0.1, 0.5, 0.9, 0.99]); a2.set_yticks(logit(yt)); a2.set_yticklabels([str(v) for v in yt])
a2.set_xlabel("system state $x$"); a2.set_ylabel("posterior $p$ (log-odds scale)")
a2.set_title("(c) augmented state $(X_t,\\Pi_t)$ for $c=0.05$: one simulated path ($\\theta=15$)", fontsize=9)
a2.legend(loc="lower right", fontsize=7.5, ncol=2)
fig.tight_layout(); fig.savefig(OUT + "Fig3.pdf"); plt.close(fig)

# ---------------- Figure 4: sensitivity ----------------
S = json.load(open("results/sens.json"))
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.2))
keys = sorted([k for k in S if k.startswith("c_")], key=lambda k: S[k]["c"])
xg = np.linspace(-2.5, 4.5, 141)
M = np.array([p_of(np.interp(xg, S[k]["x"], np.nan_to_num(np.array(S[k]["yb"], float), nan=7.0))) for k in keys])
cvals = np.array([S[k]["c"] for k in keys])
im = ax[0, 0].pcolormesh(xg, cvals, M, cmap="Blues", shading="auto", vmin=0, vmax=1)
cs_ = ax[0, 0].contour(xg, cvals, M, levels=[0.3, 0.5, 0.7, 0.9, 0.95], colors="#333333", linewidths=0.5)
ax[0, 0].clabel(cs_, fontsize=6.5, fmt="%.2f")
ax[0, 0].set_yscale("log"); ax[0, 0].set_xlabel("system state $x$"); ax[0, 0].set_ylabel("delay cost $c$")
ax[0, 0].set_title("(a) boundary $b(x,c)$", fontsize=9)
fig.colorbar(im, ax=ax[0, 0], fraction=0.05, pad=0.02)
for k, (lam, ls) in enumerate([(0.01, "-"), (0.05, "--"), (0.2, ":")]):
    r = S[f"lam_{lam}"]
    ax[0, 1].plot(r["x"], p_of(np.array(r["yb"])), color=RAMP[k + 1], ls=ls, label=f"$\\lambda={lam}$")
ax[0, 1].set_xlim(-2.5, 4.5); ax[0, 1].set_xlabel("system state $x$"); ax[0, 1].set_ylabel("$b(x)$")
ax[0, 1].set_title("(b) prior intensity $\\lambda$ ($c=0.05$)", fontsize=9)
ax[0, 1].legend(fontsize=8); ax[0, 1].grid(True, **GRID)
lab = {"shape_inc": "increasing (baseline)", "shape_dec": "decreasing", "shape_amp3": "increasing, $\\vartheta_{hi}=3$",
       "shape_flat": "increasing, $\\ell=1.5$"}
for k, (key, ls) in enumerate(zip(lab, ["-", "--", "-.", ":"])):
    r = S[key]
    ax[1, 0].plot(r["x"], p_of(np.array(r["yb"])), color=CAT[k], ls=ls, label=lab[key])
ax[1, 0].set_xlim(-2.5, 4.5); ax[1, 0].set_xlabel("system state $x$"); ax[1, 0].set_ylabel("$b(x)$")
ax[1, 0].set_title("(c) shape of $\\vartheta$ ($c=0.05$)", fontsize=9)
ax[1, 0].legend(fontsize=7.5); ax[1, 0].grid(True, **GRID)
V = Z["V_0.05"]; yg = Z["y"]; xg2 = Z["x"]
for k, pi0 in enumerate([0.0, 0.1, 0.3, 0.6]):
    if pi0 == 0:
        v = V[:, 0]
    else:
        j = np.searchsorted(yg, logit(pi0)); w = (logit(pi0) - yg[j - 1]) / (yg[j] - yg[j - 1])
        v = (1 - w) * V[:, j - 1] + w * V[:, j]
    m = (xg2 > -2.5) & (xg2 < 4.5)
    ax[1, 1].plot(xg2[m], v[m], color=RAMP[k], label=f"$\\pi_0={pi0}$")
ax[1, 1].set_xlabel("initial state $x_0$"); ax[1, 1].set_ylabel("Bayes risk $V(\\pi_0,x_0)$")
ax[1, 1].set_title("(d) initial posterior and state ($c=0.05$)", fontsize=9)
ax[1, 1].legend(fontsize=8); ax[1, 1].grid(True, **GRID)
fig.tight_layout(); fig.savefig(OUT + "Fig4.pdf"); plt.close(fig)

# ---------------- Figure 5: exponential delay ----------------
NL = json.load(open("results/nonlinear.json"))
fig, ax = plt.subplots(1, 1, figsize=(4.2, 2.8))
for k, b in enumerate(["0.0", "0.1", "0.2", "0.4"]):
    r = np.array(NL[b]["r"]); yb = np.array(NL[b]["yb"], float)
    if len(r) == 1:
        ax.hlines(p_of(yb[0]), 0, 3, color=RAMP[0], ls="--", label="$\\beta=0$ (linear)")
    else:
        m = r <= 3
        ax.plot(r[m], p_of(yb[m]), color=RAMP[k], label=f"$\\beta={b}$")
ax.set_xlabel("$r=\\log(\\Phi^\\beta/\\Phi)$"); ax.set_ylabel("alarm boundary in $p$")
ax.set_xlim(0, 3); ax.legend(fontsize=8); ax.grid(True, **GRID)
fig.tight_layout(); fig.savefig(OUT + "Fig5.pdf"); plt.close(fig)
print("figures written")
