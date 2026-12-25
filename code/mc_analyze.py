import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # run from the script folder
_os.makedirs("results", exist_ok=True); _os.makedirs("output", exist_ok=True)
import json, numpy as np, sys
from mc import summarize
from exact1d import pstar
x0=float(sys.argv[1]) if len(sys.argv)>1 else 0.0
Z=np.load(f'results/mc_x{x0}.npz'); tau,theta,names=Z['tau'],Z['theta'],list(Z['names'])
d=json.load(open('results/main.json')); cs=d['cs']
N=len(theta); half=np.arange(N)<N//2
sc_idx=[i for i,n in enumerate(names) if n.startswith('scalar')]
ps=np.array([float(names[i].split('_')[1]) for i in sc_idx])
out={}
for k,c in enumerate(cs):
    r=d['runs'][f'0.02_{c}']; Vpde=np.interp(x0,r['V_x'],r['V_lo'])
    S=summarize(tau,theta,c)
    # best scalar threshold: select on first half, evaluate on second half
    Ssel=summarize(tau[half][:,sc_idx],theta[half],c); j=np.argmin(Ssel['risk'])
    Sev=summarize(tau[~half][:,[sc_idx[j],k]],theta[~half],c)
    # sandwich thresholds (nearest grid rule)
    plo,phi=pstar(c,0.05,0.5),pstar(c,0.05,2.0)
    jlo=sc_idx[np.argmin(abs(np.log(ps/plo)))]; jhi=sc_idx[np.argmin(abs(np.log(ps/phi)))]
    out[c]=dict(V_pde=Vpde, pde={kk:float(v[k]) for kk,v in S.items()},
       scalar=dict(p=float(ps[j]), risk_eval=float(Sev['risk'][0]), se=float(Sev['risk_se'][0]),
                   pde_risk_eval=float(Sev['risk'][1]), pde_se=float(Sev['risk_se'][1]),
                   diff=float((Sev['risk'][0]-Sev['risk'][1])),
                   diff_se=float(np.std((tau[~half][:,sc_idx[j]]<theta[~half])+c*np.maximum(tau[~half][:,sc_idx[j]]-theta[~half],0)
                        -((tau[~half][:,k]<theta[~half])+c*np.maximum(tau[~half][:,k]-theta[~half],0)))/np.sqrt((~half).sum()))),
       lo=dict(p=float(ps[jlo-sc_idx[0]]),risk=float(S['risk'][jlo]),PFA=float(S['PFA'][jlo]),EDD=float(S['EDD'][jlo])),
       hi=dict(p=float(ps[jhi-sc_idx[0]]),risk=float(S['risk'][jhi]),PFA=float(S['PFA'][jhi]),EDD=float(S['EDD'][jhi])))
    o=out[c]; p=o['pde']
    print(f"c={c}: V_pde={Vpde:.4f} MC risk={p['risk']:.4f}±{p['risk_se']:.4f} PFA={p['PFA']:.4f} EDD={p['EDD']:.3f} ADD={p['ADD']:.3f} Etau={p['Etau']:.2f}")
    print(f"   best scalar p={o['scalar']['p']:.4f} risk={o['scalar']['risk_eval']:.4f} vs pde {o['scalar']['pde_risk_eval']:.4f}; diff {o['scalar']['diff']:.4f}±{o['scalar']['diff_se']:.4f}")
    print(f"   p*(lo)={o['lo']['p']:.4f} risk {o['lo']['risk']:.4f}; p*(hi)={o['hi']['p']:.4f} risk {o['hi']['risk']:.4f}")
# pathwise ordering
ok=[]
for k in range(len(cs)-1):
    ok.append(float((tau[:,k+1]<=tau[:,k]+1e-12).mean()))
print("pathwise tau_{c_{k+1}} <= tau_{c_k}:", ok)
json.dump(dict(res={str(k):v for k,v in out.items()}, pathwise=ok, N=int(N)), open(f'results/mc_summary_x{x0}.json','w'))
