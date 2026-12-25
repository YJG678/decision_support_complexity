import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
def H(p, lam, rho): return (2*lam/rho**2)*(np.log(p/(1-p)) - 1/p)
def dV(p, c, lam=0.05, rho=1.0):
    f=lambda r: 2*c/(rho**2*r*(1-r)**2)*np.exp(H(r,lam,rho)-H(p,lam,rho))
    return -quad(f, 0, p, limit=500, epsabs=1e-14, epsrel=1e-12)[0]
def pstar(c, lam=0.05, rho=1.0):
    return brentq(lambda p: dV(p,c,lam,rho)+1, 1e-6, 0.999, xtol=1e-14, rtol=1e-13)
def V0(c, lam=0.05, rho=1.0):
    A=pstar(c,lam,rho); return 1-A - quad(lambda p: dV(p,c,lam,rho),0,A,limit=200,epsabs=1e-13)[0]
if __name__=="__main__":
    for c in [0.5,1,2,5]:
        p=pstar(c); print(c, f"{p:.8f}", f"{np.log(p/(1-p)):.6f}", f"{V0(c):.6f}")
