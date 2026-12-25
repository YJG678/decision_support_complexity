"""Sensitivity study (h = 0.04): c-sweep, lambda, SNR shape."""
import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # run from the script folder
_os.makedirs("results", exist_ok=True); _os.makedirs("output", exist_ok=True)
import json, time, numpy as np
from qdsolver import SNR, solve, boundary
YL = (-12.0, 7.0)
H = 0.04
base = dict(lo=0.5, hi=2.0, ell=0.5, sign=-1, kappa=1.0)
out = {}

def run(tag, model, lam, c, init=None):
    t = time.time()
    s = solve(model, lam=lam, c=c, h=H, ylim=YL, init=init)
    yb, one = boundary(s)
    out[tag] = dict(x=s["x"].tolist(), yb=yb.tolist(), one=bool(one.all()), lam=lam, c=c,
                    V_lo=s["V"][:, 0].tolist(), iters=s["iters"])
    print(tag, s["iters"], one.all(), f"{time.time()-t:.1f}s", flush=True)
    return (s["x"], np.where(np.isnan(yb), YL[1], yb)), s

# (a) c-sweep
init = None
for c in np.exp(np.linspace(np.log(0.01), np.log(1.0), 15)):
    init, _ = run(f"c_{c:.5f}", SNR(**base), 0.05, float(c), init)
# (b) lambda
for lam in [0.01, 0.05, 0.2]:
    run(f"lam_{lam}", SNR(**base), lam, 0.05)
# (c) SNR shape
run("shape_inc", SNR(**base), 0.05, 0.05)
run("shape_dec", SNR(**{**base, "sign": 1}), 0.05, 0.05)
run("shape_amp3", SNR(**{**base, "hi": 3.0}), 0.05, 0.05)
run("shape_flat", SNR(**{**base, "ell": 1.5}), 0.05, 0.05)
json.dump(out, open("results/sens.json", "w"))
