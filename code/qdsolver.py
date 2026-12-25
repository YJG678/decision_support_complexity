"""
Monotone finite-difference solver for Bayesian quickest detection with a
state-dependent signal-to-noise ratio.

Observation (sigma = 1):
    dX_t = mu_0(X_t) dt + dB_t                 before the change,
    dX_t = mu_0(X_t) + theta(X_t) dt + dB_t    after the change,
with mu_0(x) = -kappa*x, change time with P(theta=0)=pi, Exp(lam) tail.

State: y = log Phi (posterior log-odds) and x.  With F' = theta (sigma=1),
u = F(x) and z = y - u, the generator has diffusion only in u:
    L = a_u d_uu + b_u d_u + b_z d_z,
    a_u = theta^2/2,
    b_u = theta'/2 + theta*(mu_0 + theta*pi),
    b_z = lam*(1+exp(-y)) - h(x),  h = theta^2/2 + theta*mu_0 + theta'/2.
In (u, y) coordinates the operator is
    L = a_u (d_u + d_y)^2 + b_u d_u + b_y d_y,  b_y = lam(1+e^{-y}) + theta^2(pi-1/2).
The grid is uniform in (u, y) with the same step h, so the rank-one
diffusion acts exactly along the grid diagonal (i+-1, j+-1); drifts are
upwinded along the axes.  The scheme is monotone (A = -L_h is an M-matrix).

Obstacle problem: max{A V - f, V - G} = 0 with f = c*pi, G = 1 - pi,
solved by policy (Howard) iteration with sparse LU.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class SNR:
    """theta(x) = lo + (hi-lo) * s(x), s(x) = 1/(1+exp(sign*x/ell)).
    sign = -1: theta increasing in x;  sign = +1: theta decreasing in x."""

    def __init__(self, lo=0.5, hi=2.0, ell=0.5, sign=-1, kappa=1.0):
        self.lo, self.hi, self.ell, self.sign, self.kappa = lo, hi, ell, sign, kappa

    def s(self, x):
        return 1.0 / (1.0 + np.exp(self.sign * x / self.ell))

    def theta(self, x):
        return self.lo + (self.hi - self.lo) * self.s(x)

    def dtheta(self, x):
        s = self.s(x)
        return -(self.hi - self.lo) * self.sign * s * (1 - s) / self.ell

    def F(self, x):
        # integral_0^x theta(v) dv, closed form
        a = self.sign / self.ell
        # integral of 1/(1+e^{a v}) = v - log(1+e^{a v})/a
        I = lambda v: v - np.logaddexp(0.0, a * v) / a
        return self.lo * x + (self.hi - self.lo) * (I(x) - I(0.0))

    def mu0(self, x):
        return -self.kappa * x


class ConstSNR(SNR):
    def __init__(self, rho=1.0, kappa=1.0):
        self.rho, self.kappa = rho, kappa

    def theta(self, x):
        return self.rho * np.ones_like(x)

    def dtheta(self, x):
        return np.zeros_like(x)

    def F(self, x):
        return self.rho * x


def solve(model, lam=0.05, c=1.0, h=0.04, xlim=(-3.0, 5.0), ylim=(-14.0, 4.0),
          tol=1e-12, maxit=200, verbose=False, return_all=False, init=None):
    # u-grid
    u_lo, u_hi = model.F(np.array(xlim[0])), model.F(np.array(xlim[1]))
    Nu = int(round((u_hi - u_lo) / h))
    u = u_lo + h * np.arange(Nu + 1)
    xs = np.linspace(xlim[0] - 0.5, xlim[1] + 0.5, 200001)
    x = np.interp(u, model.F(xs), xs)
    Ny = int(round((ylim[1] - ylim[0]) / h))
    y = ylim[0] + h * np.arange(Ny + 1)
    nU, nY = Nu + 1, Ny + 1
    N = nU * nY
    idx = lambda i, j: i * nY + j

    Y, X = np.meshgrid(y, x)  # shape (nU, nY), X[i,j] = x_i
    PI = 1.0 / (1.0 + np.exp(-Y))
    th, dth, m0 = model.theta(X), model.dtheta(X), model.mu0(X)
    a_u = 0.5 * th ** 2
    b_u = 0.5 * dth + th * (m0 + th * PI)
    hfun = 0.5 * th ** 2 + th * m0 + 0.5 * dth
    b_z = lam * (1.0 + np.exp(-Y)) - hfun
    f = c * PI
    G = 1.0 - PI

    I_, J_ = np.meshgrid(np.arange(nU), np.arange(nY), indexing="ij")
    rows, cols, vals = [], [], []

    def add(mask, ii, jj, w):
        # coefficient w (>=0) on neighbour (ii,jj) of node mask; contributes -w off-diag
        r = idx(I_[mask], J_[mask])
        cc = idx(ii, jj)
        rows.append(r); cols.append(cc); vals.append(-w)
        rows.append(r); cols.append(r); vals.append(w)

    interior_y = J_ < Ny  # j = Ny is Dirichlet
    b_y = b_u + b_z      # = lam*(1+e^{-y}) + theta^2*(pi-1/2): drift of log-odds
    # ---- diffusion along the noise direction: neighbours (i+1,j+1), (i-1,j-1) ----
    w = a_u / h ** 2
    m = interior_y & (I_ < Nu)
    add(m, I_[m] + 1, J_[m] + 1, w[m])
    m = interior_y & (I_ == Nu)          # x reflected at the edge: u frozen, y moves
    add(m, I_[m], J_[m] + 1, w[m])
    m = interior_y & (I_ > 0)
    add(m, I_[m] - 1, np.maximum(J_[m] - 1, 0), w[m])
    m = interior_y & (I_ == 0)
    add(m, I_[m], np.maximum(J_[m] - 1, 0), w[m])
    # ---- drift of u at fixed y: neighbours (i+-1, j), outward drift dropped ----
    m = interior_y & (I_ < Nu)
    add(m, I_[m] + 1, J_[m], (np.maximum(b_u, 0) / h)[m])
    m = interior_y & (I_ > 0)
    add(m, I_[m] - 1, J_[m], (np.maximum(-b_u, 0) / h)[m])
    # ---- drift of y at fixed u: neighbours (i, j+-1) ----
    m = interior_y
    add(m, I_[m], J_[m] + 1, (np.maximum(b_y, 0) / h)[m])
    m = interior_y & (J_ > 0)
    add(m, I_[m], J_[m] - 1, (np.maximum(-b_y, 0) / h)[m])
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(N, N))
    A.sum_duplicates()
    # remove zero self-loops produced by (j=0, b_z<0) which have zero weight anyway
    f_v, G_v = f.ravel(), G.ravel()
    dirichlet = (J_ == Ny).ravel()

    # Howard iteration
    stop = dirichlet.copy()  # default start: stop only on the Dirichlet row
    if init is not None:     # warm start from a boundary (x_b, y_b) of a coarser grid
        yb0 = np.interp(X[:, 0], init[0], init[1])
        stop = stop | (Y >= yb0[:, None]).ravel()
    V = G_v.copy()
    Id = sp.identity(N, format="csr")
    for it in range(maxit):
        S = sp.diags(stop.astype(float))
        C = sp.diags((~stop).astype(float))
        M = (C @ A + S @ Id).tocsc()
        rhs = np.where(stop, G_v, f_v)
        Vn = spla.spsolve(M, rhs)
        res_c = A @ Vn - f_v        # continuation residual
        res_s = Vn - G_v            # obstacle residual
        new_stop = (res_s >= res_c) | dirichlet
        dV = np.max(np.abs(Vn - V))
        V = Vn
        if verbose:
            print(f"  it {it}: |dV|={dV:.2e}, #stop={new_stop.sum()}")
        if np.array_equal(new_stop, stop) and it > 0:
            break
        stop = new_stop
    res = np.max(np.abs(np.maximum(A @ V - f_v, V - G_v)))
    out = dict(x=x, y=y, u=u, V=V.reshape(nU, nY), G=G, PI=PI, stop=stop.reshape(nU, nY),
               iters=it + 1, residual=res, lam=lam, c=c, h=h)
    if return_all:
        out["A"] = A
    return out


def boundary(sol, interp=True):
    """For each x-column return (y_b, one_sided) where y_b is the log-odds alarm
    level.  y_b is the first stopping node; with interp=True it is refined by
    linear extrapolation of sqrt(G-V) from the two continuation nodes below."""
    y, V, G, stop = sol["y"], sol["V"], sol["G"], sol["stop"]
    h = y[1] - y[0]
    nU = V.shape[0]
    yb = np.full(nU, np.nan)
    one = np.zeros(nU, bool)
    for i in range(nU):
        s = stop[i, :-1]  # exclude Dirichlet row
        if not s.any():
            continue
        j = np.argmax(s)
        one[i] = s[j:].all()
        if interp and j >= 2:
            g1 = np.sqrt(max(G[i, j - 1] - V[i, j - 1], 0))
            g2 = np.sqrt(max(G[i, j - 2] - V[i, j - 2], 0))
            if g2 > g1 > 0:
                yb[i] = y[j - 1] + h * g1 / (g2 - g1)
                yb[i] = min(max(yb[i], y[j - 1]), y[j])
            else:
                yb[i] = y[j]
        else:
            yb[i] = y[j]
    return yb, one


def p_of(y):
    return 1.0 / (1.0 + np.exp(-y))
