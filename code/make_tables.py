"""Write LaTeX table fragments for the revised manuscript."""
import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # run from the script folder
_os.makedirs("results", exist_ok=True); _os.makedirs("output", exist_ok=True)
import json, numpy as np, os
from qdsolver import p_of
OUT = "output/"
w = lambda name, s: open(OUT + name, "w").write(s)

# ---- Table: constant-SNR benchmark ----
b = json.load(open("results/bench1d.json"))
rows = []
for c in ["0.02", "0.05", "0.1", "0.2", "0.5", "1.0", "2.0", "5.0"]:
    r = b[c]; pe, ve = r["p_exact"], r["V0_exact"]
    ep = {h: abs(r["num"][h]["p"] - pe) for h in r["num"]}
    ev = {h: abs(r["num"][h]["V0"] - ve) for h in r["num"]}
    order = np.mean([np.log2(ev[a] / ev[bb]) for a, bb in [("0.04", "0.02"), ("0.02", "0.01"), ("0.01", "0.005")]])
    f = lambda v: f"{v:.1e}".replace("e-0", "e-")
    sci = lambda v: "$" + f"{v:.1e}".split("e")[0] + "\\cdot10^{" + str(int(f"{v:.1e}".split("e")[1])) + "}$"
    rows.append(f"{float(c):g} & {pe:.4f} & {sci(ep['0.04'])} & {sci(ep['0.005'])} & {ve:.4f} & "
                f"{sci(ev['0.04'])} & {sci(ev['0.005'])} & {order:.2f}\\\\")
w("tab_const.tex", "\n".join(rows) + "\n")

# ---- Table: grid convergence, state-dependent ----
d = json.load(open("results/main.json"))
rows = []
for c in [0.05, 0.2]:
    vals = {}
    for h in d["hs"]:
        r = d["runs"][f"{h}_{c}"]; x = np.array(r["x"]); yb = np.array(r["yb"])
        vals[h] = [p_of(np.interp(xv, x, yb)) for xv in [-1, 0, 1, 2]] + [np.interp(0.0, r["V_x"], r["V_lo"])]
    for k, h in enumerate(d["hs"]):
        lead = f"\\multirow{{4}}{{*}}{{{c:g}}}" if k == 0 else ""
        rows.append(f"{lead} & {h:g} & " + " & ".join(f"{v:.4f}" for v in vals[h]) + "\\\\")
    rich = [2 * vals[0.02][i] - vals[0.04][i] for i in range(5)]
    rows.append(" & extrap. & " + " & ".join(f"{v:.4f}" for v in rich) + "\\\\")
    if c == 0.05:
        rows.append("\\midrule")
w("tab_conv.tex", "\n".join(rows) + "\n")

# ---- Table: operating characteristics ----
m = json.load(open("results/mc_summary_x0.0.json"))
rows = []
for c in ["0.02", "0.05", "0.1", "0.2"]:
    o = m["res"][c]; p = o["pde"]
    rows.append(f"{float(c):g} & {o['V_pde']:.4f} & {p['risk']:.4f} $\\pm$ {p['risk_se']:.4f} & {p['PFA']:.4f} & "
                f"{p['EDD']:.3f} & {p['ADD']:.3f} & {p['Etau']:.2f}\\\\")
w("tab_oc.tex", "\n".join(rows) + "\n")

# ---- Table: value of state augmentation ----
rows = []
for tag, name in [("inc", "increasing $\\vartheta$"), ("dec", "decreasing $\\vartheta$")]:
    fn = f"results/mc2_{tag}.json"
    if not os.path.exists(fn):
        continue
    r = json.load(open(fn))
    for k, c in enumerate(["0.02", "0.05", "0.1", "0.2"]):
        o = r[c]
        lead = f"\\multirow{{4}}{{*}}{{{name}}}" if k == 0 else ""
        pm = lambda t: f"{t[0]:+.4f} $\\pm$ {t[1]:.4f}"
        rows.append(f"{lead} & {float(c):g} & {o['pde'][0]:.4f} & {pm(o['d_scal'])} & {pm(o['d_hi'])} & {pm(o['d_mis'])}\\\\")
    if tag == "inc":
        rows.append("\\midrule")
w("tab_aug.tex", "\n".join(rows) + "\n")

# ---- Table: exponential delay ----
n = json.load(open("results/mc_nl.json"))
rows = []
for bta in ["0.0", "0.1", "0.2", "0.4"]:
    o = n[bta]
    lin = "---" if bta == "0.0" else f"{o['d_linrule']:+.3f} $\\pm$ {o['d_linrule_se']:.3f}"
    rows.append(f"{float(bta):g} & {o['V_pde']:.4f} & {o['risk']:.4f} $\\pm$ {o['se']:.4f} & {o['PFA']:.4f} & "
                f"{o['Eg']:.3f} & {o['EDD']:.3f} & {lin}\\\\")
w("tab_nl.tex", "\n".join(rows) + "\n")
print("tables written")
