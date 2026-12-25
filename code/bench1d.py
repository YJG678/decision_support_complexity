import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # run from the script folder
_os.makedirs("results", exist_ok=True); _os.makedirs("output", exist_ok=True)
import json, numpy as np
from solve1d import solve1d
from exact1d import pstar, V0
out={}
for c in [0.02,0.05,0.1,0.2,0.5,1.0,2.0,5.0]:
    ps=pstar(c); v0=V0(c); row=dict(p_exact=ps, V0_exact=v0, num={})
    for h in [0.04,0.02,0.01,0.005]:
        yn,yi,V,y=solve1d(lam=0.05,rho=1.0,c=c,h=h,ylim=(-12.0,7.0))
        row['num'][str(h)]=dict(p=1/(1+np.exp(-yi)), p_node=1/(1+np.exp(-yn)), V0=float(V[0]))
    out[str(c)]=row
    print(c, f"{ps:.5f}", [f"{row['num'][k]['p']-ps:+.1e}" for k in row['num']], f"V0={v0:.5f}", [f"{row['num'][k]['V0']-v0:+.1e}" for k in row['num']])
# domain check
yn,yi,V,y=solve1d(c=1.0,h=0.01,ylim=(-20.0,7.0)); yn2,yi2,V2,y2=solve1d(c=1.0,h=0.01,ylim=(-12.0,7.0))
out['domain_check']=dict(p_m20=1/(1+np.exp(-yi)), p_m12=1/(1+np.exp(-yi2)))
print(out['domain_check'])
json.dump(out,open('results/bench1d.json','w'))
