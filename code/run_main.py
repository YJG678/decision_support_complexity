"""State-dependent experiment: boundaries b_c(x) for several c on a sequence of
grids, convergence table, one-sidedness, discrete ordering checks."""
import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # run from the script folder
_os.makedirs("results", exist_ok=True); _os.makedirs("output", exist_ok=True)
import json, time, numpy as np
from qdsolver import SNR, solve, boundary, p_of
from exact1d import pstar

LAM = 0.05
CS = [0.02, 0.05, 0.1, 0.2]
HS = [0.08, 0.04, 0.02]
YLIM = (-12.0, 7.0)
model = SNR(lo=0.5, hi=2.0, ell=0.5, sign=-1, kappa=1.0)   # theta increasing in x

out = {"lam": LAM, "cs": CS, "hs": HS, "runs": {}}
prev = {}
sols = {}
for h in HS:
    for c in CS:
        t = time.time()
        init = prev.get(c)
        s = solve(model, lam=LAM, c=c, h=h, init=init, ylim=YLIM)
        yb, one = boundary(s)
        prev[c] = (s["x"], np.where(np.isnan(yb), 7.0, yb))
        key = f"{h}_{c}"
        out["runs"][key] = dict(x=s["x"].tolist(), yb=yb.tolist(), one_sided=bool(one.all()),
                                iters=s["iters"], residual=s["residual"],
                                secs=time.time() - t,
                                V_x=s["x"].tolist(), V_lo=s["V"][:, 0].tolist())
        sols[(h, c)] = s
        print(h, c, s["iters"], f"{s['residual']:.1e}", f"{time.time()-t:.1f}s", one.all(), flush=True)
    # discrete ordering checks on this grid
    for c1, c2 in zip(CS[1:], CS[:-1]):     # c1 > c2
        V1, V2 = sols[(h, c1)]["V"], sols[(h, c2)]["V"]
        D1, D2 = sols[(h, c1)]["stop"], sols[(h, c2)]["stop"]
        out["runs"][f"order_{h}_{c1}_{c2}"] = dict(minV1mV2=float((V1 - V2).min()),
                                                  D2_subset_D1=bool((~D2 | D1).all()))
        print("  order", c1, c2, (V1 - V2).min(), (~D2 | D1).all())
out["sandwich"] = {str(c): [pstar(c, LAM, model.lo), pstar(c, LAM, model.hi)] for c in CS}
json.dump(out, open("results/main.json", "w"))
np.savez_compressed("results/main_fine.npz",
                    **{f"V_{c}": sols[(HS[-1], c)]["V"] for c in CS},
                    **{f"stop_{c}": sols[(HS[-1], c)]["stop"] for c in CS},
                    x=sols[(HS[-1], CS[0])]["x"], y=sols[(HS[-1], CS[0])]["y"])
