"""Audit: recompute every numerical statement made in the text of Sections 7-8
(and the response letter) from the files in results/, and report PASS/FAIL.

    python check_claims.py            # uses results/ next to this script
"""
import os, json, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
from qdsolver import SNR, ConstSNR, solve, boundary, p_of
from solve1d import solve1d
from exact1d import pstar

R = lambda f: json.load(open(os.path.join("results", f)))
logit = lambda p: np.log(p / (1 - p))
nfail = 0
LINES = []
def check(where, claim, ok, detail=""):
    global nfail
    nfail += (not ok)
    line = f"[{'PASS' if ok else 'FAIL'}] {where}: {claim}" + (f"  ({detail})" if detail else "")
    print(line); LINES.append(line)

# ------------------------------------------------------------------ 7.1 / 7.2
b = R("bench1d.json")
cs8 = ["0.02", "0.05", "0.1", "0.2", "0.5", "1.0", "2.0", "5.0"]
e_coarse = max(abs(b[c]["num"]["0.04"]["p"] - b[c]["p_exact"]) for c in cs8)
e_fine = max(abs(b[c]["num"]["0.005"]["p"] - b[c]["p_exact"]) for c in cs8)
orders = [np.mean([np.log2(abs(b[c]["num"][h1]["V0"] - b[c]["V0_exact"]) / abs(b[c]["num"][h2]["V0"] - b[c]["V0_exact"]))
                   for h1, h2 in [("0.04", "0.02"), ("0.02", "0.01"), ("0.01", "0.005")]]) for c in cs8]
check("Sec 7.2 Results", "max threshold error at h=0.04 (text: 'at most 1.3e-3')", e_coarse <= 1.35e-3, f"{e_coarse:.3e}")
check("Sec 7.2 Results", "max threshold error at h=0.005 (text: 'at most 1.3e-4')", e_fine <= 1.35e-4, f"{e_fine:.3e}")
check("Sec 7.2 Results", "observed order of V(0) (text: '1.00', range 0.99-1.01)",
      0.985 <= min(orders) and max(orders) <= 1.015, f"{min(orders):.3f}-{max(orders):.3f}, mean {np.mean(orders):.3f}")
dc = b["domain_check"]
check("Sec 7.2 Boundary behaviour", "y_min=-12 vs -20 changes threshold (c=1) by < 1e-12",
      abs(dc["p_m20"] - dc["p_m12"]) < 1e-12, f"{abs(dc['p_m20'] - dc['p_m12']):.1e}")
check("Sec 7.2 Results", "for c>=0.5 the threshold is below 0.18 (so P(false alarm)=1-p* > 0.82)",
      max(b[c]["p_exact"] for c in ["0.5", "1.0", "2.0", "5.0"]) < 0.18,
      f"p*(0.5)={b['0.5']['p_exact']:.4f}")
# 2D solver on the constant-SNR model reproduces the 1D solution
s2 = solve(ConstSNR(1.0), lam=0.05, c=0.05, h=0.04, ylim=(-12.0, 7.0))
p2 = p_of(boundary(s2)[0])
yn, yi, V1, y1 = solve1d(lam=0.05, rho=1.0, c=0.05, h=0.04, ylim=(-12.0, 7.0))
p1 = p_of(yi)
check("Sec 7.2 Results", "2D solver, constant SNR: boundary independent of x and equal to 1D value (same h)",
      np.nanmax(np.abs(p2 - p1)) < 5e-5, f"1D {p1:.5f}; 2D range {np.nanmin(p2):.5f}-{np.nanmax(p2):.5f}")
try:
    import mpmath as mp
    mp.mp.dps = 25
    lam, rho, c = mp.mpf("0.05"), 1, 1
    H = lambda p: 2 * lam / rho ** 2 * (mp.log(p / (1 - p)) - 1 / p)
    dV = lambda p: -mp.quad(lambda r: 2 * c / (rho ** 2 * r * (1 - r) ** 2) * mp.e ** (H(r) - H(p)), [0, p / 4, p / 2, p])
    pmp = mp.findroot(lambda p: dV(p) + 1, mp.mpf("0.0705"))
    check("Sec 7.2 Semi-analytic", "multiple precision reproduces the double-precision p*(c=1) to 8 digits",
          abs(float(pmp) - b["1.0"]["p_exact"]) < 5e-9, f"{float(pmp):.10f} vs {b['1.0']['p_exact']:.10f}")
except ImportError:
    print("[SKIP] mpmath not installed: multiple-precision check not run")

# ------------------------------------------------------------------ 7.3
d = R("main.json")
model = SNR(lo=0.5, hi=2.0, ell=0.5, sign=-1, kappa=1.0)
xeq = brentq(lambda x: -x + float(model.theta(np.array(x))), 0.5, 4)
check("Sec 7.3 Model", "post-change equilibrium x~1.97 with SNR~1.97", abs(xeq - 1.97) < 0.005,
      f"x*={xeq:.4f}, theta={float(model.theta(np.array(xeq))):.4f}")
check("Sec 7.3 Model", "pre-change SNR at x=0 ~1.25; stationary sd 0.71",
      abs(float(model.theta(np.array(0.0))) - 1.25) < 1e-9 and abs(1 / np.sqrt(2) - 0.71) < 0.005)
nun = len(d["runs"]["0.02_0.02"]["x"]) * (int(round(19 / 0.02)) + 1)
check("Sec 7.1/7.3", "finest grid has 576 x 951, about 5.5e5 unknowns", nun == 576 * 951, f"{nun}")
ok1 = all(d["runs"][f"{h}_{c}"]["one_sided"] for h in d["hs"] for c in d["cs"])
check("Sec 7.3 Structural checks (i)", "one-sided on every grid and every c", ok1)
mins = [d["runs"][k]["minV1mV2"] for k in d["runs"] if k.startswith("order")]
nest = all(d["runs"][k]["D2_subset_D1"] for k in d["runs"] if k.startswith("order"))
check("Sec 7.3 Structural checks (ii)", "V_c1 - V_c2 >= -3e-12 and D_c2 subset of D_c1", min(mins) >= -3e-12 and nest, f"min {min(mins):.1e}")
top = all(np.nanmax(d["runs"][f"{h}_{c}"]["yb"]) < 7.0 and not np.isnan(d["runs"][f"{h}_{c}"]["yb"]).any()
          for h in d["hs"] for c in d["cs"])
check("Sec 7.3 Structural checks (iii)", "top row y_max=7 lies in the stopping region", top)
okb = True
for h in d["hs"]:
    for c in d["cs"]:
        p = p_of(np.array(d["runs"][f"{h}_{c}"]["yb"]))
        lo, hi = d["sandwich"][str(c)]
        okb &= (p.min() >= lo - 1e-9) and (p.max() <= hi + 1e-9)
check("Sec 7.3 Structural checks (iv)", "boundaries within the bracketing bounds (all grids)", okb)
mono = all(np.all(np.diff(p_of(np.array(d["runs"][f"0.02_{c}"]["yb"]))) >= -1e-4) for c in d["cs"])
check("Sec 7.3 Boundaries", "boundaries increasing in x (h=0.02; up to 1e-4 grid noise)", mono)
x = np.array(d["runs"]["0.02_0.2"]["x"]); p = p_of(np.array(d["runs"]["0.02_0.2"]["yb"]))
v1, v2 = np.interp(-2.5, x, p), p[-1]
check("Sec 7.3 Boundaries", "c=0.2: from 0.50 at x=-2.5 to 0.83 at the right end x=5",
      round(v1, 2) == 0.50 and round(v2, 2) == 0.83, f"{v1:.4f} at x=-2.5, {v2:.4f} at x={x[-1]:.2f}")
def bval(h, c, xv): r = d["runs"][f"{h}_{c}"]; return p_of(np.interp(xv, r["x"], r["yb"]))
db = max(abs(bval(0.02, c, xv) - bval(0.04, c, xv)) for c in [0.05, 0.2] for xv in [-1, 0, 1, 2])
dv = max(abs(np.interp(0, d["runs"][f"0.02_{c}"]["V_x"], d["runs"][f"0.02_{c}"]["V_lo"]) -
             np.interp(0, d["runs"][f"0.04_{c}"]["V_x"], d["runs"][f"0.04_{c}"]["V_lo"])) for c in [0.05, 0.2])
check("Sec 7.3 Convergence", "h=0.04 vs 0.02: boundaries change <= 7e-4, value <= 9e-4",
      db <= 7.5e-4 and dv <= 9.5e-4, f"boundary {db:.1e}, value {dv:.1e}")
res = max(d["runs"][f"{h}_{c}"]["residual"] for h in d["hs"] for c in d["cs"])
nl = R("nonlinear.json")
res = max(res, max(nl[k]["res"] for k in nl))
check("Sec 7.1 Algorithm", "final residual below 5e-9 (Tables 4 and 7)", res < 5e-9, f"max {res:.1e}")

# ------------------------------------------------------------------ 7.4
m = R("mc_summary_x0.0.json")
zs = [(m["res"][c]["pde"]["risk"] - m["res"][c]["V_pde"]) / m["res"][c]["pde"]["risk_se"] for c in m["res"]]
check("Sec 7.4", "MC risk within 2.4 SE of V(0,0), all differences positive", max(zs) <= 2.4 and min(zs) > 0,
      ", ".join(f"{z:.2f}" for z in zs))
pfa = (m["res"]["0.02"]["pde"]["PFA"], m["res"]["0.2"]["pde"]["PFA"])
edd = (m["res"]["0.02"]["pde"]["EDD"], m["res"]["0.2"]["pde"]["EDD"])
check("Sec 7.4", "PFA from about 1% to about 18%; expected delay halves",
      round(100 * pfa[0]) == 1 and round(100 * pfa[1]) == 18 and abs(edd[1] / edd[0] - 0.5) < 0.03,
      f"PFA {pfa[0]:.4f}->{pfa[1]:.4f}, EDD ratio {edd[1]/edd[0]:.3f}")
check("Sec 7.4", "pathwise ordering on all paths", min(m["pathwise"]) == 1.0, str(m["pathwise"]))
inc, dec = R("mc2_inc.json"), R("mc2_dec.json")
def rel(t, key): return [t[c][key][0] / t[c]["pde"][0] for c in ["0.02", "0.05", "0.1", "0.2"]]
def ab(t, key): return [t[c][key][0] for c in ["0.02", "0.05", "0.1", "0.2"]]
def se(t, key): return [t[c][key][0] / t[c][key][1] for c in ["0.02", "0.05", "0.1", "0.2"]]
mi, md = ab(inc, "d_mis"), ab(dec, "d_mis")
check("Sec 7.4 (M)", "inc: +0.006 to +0.020, i.e. 3.6-6.4% of the optimal risk",
      round(min(mi), 3) == 0.006 and round(max(mi), 3) == 0.020 and round(100*min(rel(inc,'d_mis')),1) == 3.6
      and round(100*max(rel(inc,'d_mis')),1) == 6.4,
      f"{min(mi):.4f}-{max(mi):.4f}; {100*min(rel(inc,'d_mis')):.1f}-{100*max(rel(inc,'d_mis')):.1f}%")
check("Sec 7.4 (M)", "dec: +0.015 to +0.034, i.e. 1.9-13.3% of the optimal risk",
      round(min(md), 3) == 0.015 and round(max(md), 3) == 0.034 and round(100*min(rel(dec,'d_mis')),1) == 1.9
      and round(100*max(rel(dec,'d_mis')),1) == 13.3,
      f"{min(md):.4f}-{max(md):.4f}; {100*min(rel(dec,'d_mis')):.1f}-{100*max(rel(dec,'d_mis')):.1f}%")
check("Sec 7.4 (M)", "at least 6.8 standard errors in every case", round(min(se(inc, "d_mis") + se(dec, "d_mis")), 1) >= 6.8,
      f"min {min(se(inc,'d_mis')+se(dec,'d_mis')):.1f} SE")
sc = ab(inc, "d_scal") + ab(dec, "d_scal")
check("Sec 7.4 (S)", "excess at most 0.003 and at most 2.4 SE", max(sc) <= 0.003 and round(max(se(inc, "d_scal") + se(dec, "d_scal")), 1) <= 2.4,
      f"max {max(sc):.4f}, max {max(se(inc,'d_scal')+se(dec,'d_scal')):.1f} SE")
hi_i, hi_d = ab(inc, "d_hi"), ab(dec, "d_hi")
check("Sec 7.4 (H) / G3", "inc: at most 0.002; dec: 0.04-0.38",
      max(hi_i) <= 0.002 and round(min(hi_d), 2) == 0.04 and round(max(hi_d), 2) == 0.38,
      f"inc max {max(hi_i):.4f}; dec {min(hi_d):.4f}-{max(hi_d):.4f}")

# ------------------------------------------------------------------ 7.5
S = R("sens.json")
keys = sorted([k for k in S if k.startswith("c_")], key=lambda k: S[k]["c"])
B = np.array([p_of(np.array(S[k]["yb"])) for k in keys])
check("Sec 7.5 (a)", "boundary nonincreasing in c at every state (15 costs)", np.all(np.diff(B, axis=0) <= 1e-9))
xs = np.array(S[keys[0]]["x"]); w = (xs >= -2.5) & (xs <= 4.5)
spread = B[:, w].max(1) - B[:, w].min(1); kmax = int(np.argmax(spread))
check("Sec 7.5 (a)", "dependence on x strongest for intermediate costs", 0 < kmax < len(keys) - 1,
      f"largest spread {spread[kmax]:.3f} at c={S[keys[kmax]]['c']:.3f}")
L = [p_of(np.array(S[f"lam_{l}"]["yb"])) for l in [0.01, 0.05, 0.2]]
check("Sec 7.5 (b)", "larger lambda raises the boundary at every state", np.all(L[1] >= L[0] - 1e-9) and np.all(L[2] >= L[1] - 1e-9))
pi_, pd_ = p_of(np.array(S["shape_inc"]["yb"])), p_of(np.array(S["shape_dec"]["yb"]))
check("Sec 7.5 (c)", "decreasing SNR gives a decreasing boundary", np.all(np.diff(pd_) <= 1e-4))
xa = np.array(S["shape_amp3"]["x"]); pa = p_of(np.array(S["shape_amp3"]["yb"]))
xi = np.array(S["shape_inc"]["x"]); grid = np.linspace(-2.5, 4.5, 141)
check("Sec 7.5 (c)", "amplitude 3 raises the boundary at all states",
      np.all(np.interp(grid, xa, pa) >= np.interp(grid, xi, pi_) - 1e-9))
xf = np.array(S["shape_flat"]["x"]); pf = p_of(np.array(S["shape_flat"]["yb"]))
rf, ri = np.ptp(np.interp(grid, xf, pf)), np.ptp(np.interp(grid, xi, pi_))
check("Sec 7.5 (c)", "flatter SNR gives a flatter boundary", rf < ri, f"range {rf:.3f} vs {ri:.3f}")
oks = all(S[k]["one"] for k in S)
for k in S:
    lam, c = S[k]["lam"], S[k]["c"]
    hi = 3.0 if k == "shape_amp3" else 2.0
    p = p_of(np.array(S[k]["yb"]))
    oks &= (p.min() >= pstar(c, lam, 0.5) - 1e-9) and (p.max() <= pstar(c, lam, hi) + 1e-9)
check("Sec 7.5 / letter", "all 22 sensitivity runs one-sided and within their bracketing bounds", oks and len(S) == 22, f"{len(S)} runs")
Z = np.load("results/main_fine.npz"); V = Z["V_0.05"]; yg = Z["y"]; xg = Z["x"]; wx = (xg > -2.5) & (xg < 4.5)
def Vpi(pi0):
    if pi0 == 0: return V[:, 0]
    j = np.searchsorted(yg, logit(pi0)); t = (logit(pi0) - yg[j - 1]) / (yg[j] - yg[j - 1])
    return (1 - t) * V[:, j - 1] + t * V[:, j]
curves = [Vpi(p0)[wx] for p0 in [0.0, 0.1, 0.3, 0.6]]
check("Sec 7.5 (d)", "V decreases in x0", all(np.all(np.diff(cv) <= 1e-9) for cv in curves))
check("Sec 7.5 (d)", "V decreases in pi0 for pi0 >= 0.1 at every state", all(np.all(curves[k + 1] <= curves[k] + 1e-9) for k in [1, 2]))
inc01 = curves[1] - curves[0]; xw = xg[wx]
check("Sec 7.5 (d)", "pi0: 0 -> 0.1 increases V only for x0 <= -1, by at most 0.0022",
      (inc01 <= 1e-12).all() or (xw[inc01 > 0].max() <= -0.99 and round(inc01.max(), 4) <= 0.0022),
      f"increase on x0 in [{xw[inc01 > 0].min():.2f}, {xw[inc01 > 0].max():.2f}], max {inc01.max():.4f}")
rng_ = [np.ptp(cv) for cv in curves]
check("Sec 7.5 (d)", "effect of x0 larger when pi0 larger", all(np.diff(rng_) > 0), ", ".join(f"{r:.4f}" for r in rng_))

# ------------------------------------------------------------------ 7.6
nc = R("nl_check.json"); N = R("mc_nl.json")
dgrid = max(abs(nc[f"0.04_0.04_5.0_{bt}"]["V0"] - nl[str(bt)]["V0"]) for bt in [0.2, 0.4])
ddom = max(abs(nc[f"0.02_0.02_4.0_{bt}"]["V0"] - nl[str(bt)]["V0"]) for bt in [0.2, 0.4])
check("Sec 7.6", "doubling the steps changes V(0,0) by at most 4e-4", dgrid <= 4e-4, f"{dgrid:.1e}")
check("Sec 7.6", "r_max=4 instead of 5 leaves V(0,0) unchanged to 12 digits", ddom < 1e-12, f"{ddom:.1e}")
pb = {k: p_of(nl[k]["yb"][0]) for k in nl}
check("Sec 7.6", "alarm level at r=0: 0.887, 0.858, 0.826, 0.758",
      [round(pb[k], 3) for k in ["0.0", "0.1", "0.2", "0.4"]] == [0.887, 0.858, 0.826, 0.758],
      ", ".join(f"{pb[k]:.4f}" for k in ["0.0", "0.1", "0.2", "0.4"]))
check("Sec 7.6", "stopping set one-sided for every r", all(nl[k]["one"] for k in nl))
dec_r = all(np.all(np.diff(np.array(nl[k]["yb"], float)) <= 1e-9) for k in ["0.1", "0.2", "0.4"])
check("Sec 7.6", "boundary decreasing in r", dec_r)
zn = [abs(N[k]["risk"] - N[k]["V_pde"]) / N[k]["se"] for k in ["0.0", "0.1", "0.2", "0.4"]]
check("Sec 7.6", "MC risks within about one SE (max 1.2)", max(zn) <= 1.2, ", ".join(f"{z:.2f}" for z in zn))
check("Sec 7.6", "pathwise ordering in beta on all paths", min(N["pathwise"]) == 1.0)
pf_ = [N[k]["PFA"] for k in ["0.0", "0.1", "0.2", "0.4"]]; ed_ = [N[k]["EDD"] for k in ["0.0", "0.1", "0.2", "0.4"]]
check("Sec 7.6", "larger beta: higher PFA, shorter delay", np.all(np.diff(pf_) > 0) and np.all(np.diff(ed_) < 0))
check("Sec 7.6", "linear rule: excess 0.045 at beta=0.1, exceeds optimal risk at beta=0.4",
      round(N["0.1"]["d_linrule"], 3) == 0.045 and N["0.4"]["d_linrule"] > N["0.4"]["V_pde"])

# ------------------------------------------------------------------ Section 8
b05, b10 = bval(0.02, 0.05, 0.0), bval(0.02, 0.1, 0.0)
check("Sec 8 (G2)", "band at x=0 for c in [0.05,0.1] is 0.852 <= p < 0.932", (round(b10, 3), round(b05, 3)) == (0.852, 0.932),
      f"{b10:.4f}, {b05:.4f}")
keep = m["res"]["0.05"]["V_pde"] + 0.05 * m["res"]["0.05"]["pde"]["EDD"]; opt = m["res"]["0.1"]["V_pde"]
check("Sec 8 (G4)", "0.1904 + 0.05 x 3.232 = 0.352 vs optimal 0.3345 (about 5%)",
      round(keep, 3) == 0.352 and round(opt, 4) == 0.3345 and round(100 * (keep - opt) / keep) == 5,
      f"{keep:.4f} vs {opt:.4f}, {100*(keep-opt)/keep:.1f}%")
print(f"\n{nfail} check(s) failed")
os.makedirs("output", exist_ok=True)
open("output/claims_report.txt", "w").write("\n".join(LINES) + f"\n\n{nfail} check(s) failed\n")
sys.exit(1 if nfail else 0)
