import numpy as np
from scipy.linalg import solve_banded
def solve1d(lam=0.05, rho=1.0, c=1.0, h=0.01, ylim=(-14.0,4.0), central=False):
    y=np.arange(ylim[0], ylim[1]+h/2, h); n=len(y)
    PI=1/(1+np.exp(-y)); G=1-PI; f=c*PI
    a=0.5*rho**2/h**2; b=lam*(1+np.exp(-y))+rho**2*(PI-0.5)
    if central:  # central differences where monotone (a >= |b|/(2h))
        up=a+b/(2*h); lo=a-b/(2*h)
        bad=(up<0)|(lo<0); up[bad]=a+np.maximum(b[bad],0)/h; lo[bad]=a+np.maximum(-b[bad],0)/h
    else:
        up=a+np.maximum(b,0)/h; lo=a+np.maximum(-b,0)/h
    lo=lo.copy(); lo[0]=0.0
    diag=up+lo
    stop=np.zeros(n,bool); stop[-1]=True; V=G.copy()
    for it in range(500):
        ab=np.zeros((3,n))
        d=np.where(stop,1.0,diag); u_=np.where(stop,0.0,-up); l_=np.where(stop,0.0,-lo)
        ab[1]=d; ab[0,1:]=u_[:-1]; ab[2,:-1]=l_[1:]
        rhs=np.where(stop,G,f); Vn=solve_banded((1,1),ab,rhs)
        AV=diag*Vn; AV[:-1]-=up[:-1]*Vn[1:]; AV[1:]-=lo[1:]*Vn[:-1]
        ns=(Vn-G>=AV-f); ns[-1]=True
        if np.array_equal(ns,stop): break
        stop=ns; V=Vn
    j=np.argmax(stop); g1=np.sqrt(max(G[j-1]-Vn[j-1],0)); g2=np.sqrt(max(G[j-2]-Vn[j-2],0))
    yi=y[j-1]+h*g1/(g2-g1)
    return y[j], yi, Vn, y
if __name__=="__main__":
    ex=np.log(0.0705277/(1-0.0705277))
    for cen in [False, True]:
      for h in [0.08,0.04,0.02,0.01,0.005]:
        yn,yi,V,y=solve1d(h=h, central=cen)
        print(cen, h, round(yn,4), round(yi,4), "err_node",round(yn-ex,4),"err_interp",round(yi-ex,5))
