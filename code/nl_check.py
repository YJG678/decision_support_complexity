import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # run from the script folder
_os.makedirs("results", exist_ok=True); _os.makedirs("output", exist_ok=True)
import json, numpy as np
from nonlinear import solve_exp
out={}
for (hy,hr,rmax) in [(0.04,0.04,5.0),(0.02,0.02,4.0)]:
    for b in [0.2,0.4]:
        s=solve_exp(b,hy=hy,hr=hr,rmax=rmax)
        out[f"{hy}_{hr}_{rmax}_{b}"]=dict(V0=float(s['V'][0,0]), p0=float(1/(1+np.exp(-s['yb'][0]))))
        print(hy,hr,rmax,b,out[f"{hy}_{hr}_{rmax}_{b}"],flush=True)
json.dump(out,open('results/nl_check.json','w'))
