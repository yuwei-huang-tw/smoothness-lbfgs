"""
smooth_lbfgs.py -- L-BFGS preconditioned with a smoothness Hessian (+ ridge)

Reference implementation of the method studied in the accompanying paper.

Problem class
    f(x) = f_smooth(x) + f_other(x)
  f_smooth : quadratic, exact constant Hessian H_s (e.g. velocity / acceleration penalty on a trajectory)
  f_other  : anything differentiable that you only have gradients for (e.g. a penalty on an SDF)

Method
    H0 = gamma * M^-1,        M = H_s + rho * I,        gamma = s'y / (y'M^-1 y)      (newest pair)
  - M^-1 is applied with a sparse LU factorization computed once (banded -> O(n) per solve).
  - rho (ridge) sets the *shape*  : spatial locality  ell = (4 w / rho)^(1/4) waypoints, see `ridge_for_length`.
  - gamma sets the *amplitude*    : calibrates the gain to the curvature actually observed along the steps.
  - Recommended defaults (see paper): scale=True, damping=False, no obstacle term in M.

Quick start
    prob = TrajectoryProblem()
    res  = lbfgs(prob.f, prob.grad, prob.init_guess(), precond=prob.preconditioner(ridge=1e-2),
                 opts=Options(history=4, max_step=0.5), extra=lambda: prob.n_sdf)
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import line_search
from scipy.sparse.linalg import splu

warnings.filterwarnings("ignore", message="The line search algorithm did not converge")


# =============================================================================
# Smoothness operators
# =============================================================================
def difference_matrices(n_points):
    """First and second finite-difference operators on the FULL path (endpoints included)."""
    D1 = sp.diags([-1.0, 1.0], [0, 1], shape=(n_points - 1, n_points), format="csr")
    D2 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n_points - 2, n_points), format="csr")
    return D1, D2


def third_difference(n_points):
    return sp.diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(n_points - 3, n_points), format="csr")


def smoothness_hessian(n_points, dim, w_vel, w_acc, w_jerk=0.0):
    """Constant Hessian of  0.5*w_vel*|D1 p|^2 + 0.5*w_acc*|D2 p|^2 + 0.5*w_jerk*|D3 p|^2  w.r.t. the free waypoints."""
    D1, D2 = difference_matrices(n_points)
    D1i, D2i = D1[:, 1:-1], D2[:, 1:-1]
    H = w_vel * (D1i.T @ D1i) + w_acc * (D2i.T @ D2i)
    if w_jerk:
        D3i = third_difference(n_points)[:, 1:-1]
        H = H + w_jerk * (D3i.T @ D3i)
    return sp.kron(H.tocsc(), sp.identity(dim), format="csc")


def ridge_for_length(w_acc, ell):
    """Ridge giving a Green's-function e-fold length `ell` (in waypoints):  rho = 4 w / ell^4."""
    return 4.0 * w_acc / ell ** 4


# =============================================================================
# Preconditioners
# =============================================================================
class Preconditioner:
    """M = H + ridge*I with H sparse SPD.  solve(v) = M^-1 v (factorized once), matvec(v) = M v."""

    def __init__(self, H, ridge):
        self.H = H.tocsc()
        self.ridge = ridge
        self._factor(self.H)

    def _factor(self, H):
        n = H.shape[0]
        self.M = (H + self.ridge * sp.identity(n, format="csc")).tocsc()
        self.lu = splu(self.M)

    def solve(self, v):
        return self.lu.solve(v)

    def matvec(self, v):
        return self.M @ v

    def refresh(self, x):           # stateless by default
        pass


# =============================================================================
# L-BFGS with pluggable H0
# =============================================================================
@dataclass
class Options:
    history: int = 4
    max_iter: int = 200
    gtol: float = 1e-6
    max_step: float | None = None   # cap on the largest per-waypoint displacement per iteration
    block: int = 2                  # coordinates per waypoint (used by max_step)
    scale: bool = True              # gamma = s'y / y'M^-1 y   (preconditioned case)
    damping: bool = False           # Powell damping (off: strong Wolfe already gives s'y > 0)
    damping_threshold: float = 0.2
    refresh_every: int = 5          # only used by preconditioners whose refresh() does something
    c1: float = 1e-4
    c2: float = 0.9


@dataclass
class Result:
    x: np.ndarray
    f: float
    gn: float
    iterates: list
    f_hist: np.ndarray
    gn_hist: np.ndarray
    gammas: list
    alphas: list
    stats: np.ndarray = None        # columns: wall time, #f evals, #grad evals, extra counter (e.g. SDF queries)


def lbfgs(fun, grad, x0, precond: Preconditioner | None = None, opts: Options | None = None, extra=None):
    """Minimize fun with L-BFGS.  precond=None -> standard L-BFGS (H0 = gamma I, gamma = s'y / y'y)."""
    o = opts or Options()
    cnt = {"f": 0, "g": 0}

    def F(x):
        cnt["f"] += 1
        return fun(x)

    def G(x):
        cnt["g"] += 1
        return grad(x)

    t0 = time.perf_counter()
    if precond is not None:
        precond.refresh(np.asarray(x0, float))      # (re)factorization counts as method cost
    ident = lambda v: v
    Minv = precond.solve if precond is not None else ident
    Mmul = precond.matvec if precond is not None else ident

    x = np.array(x0, float)
    f, g = F(x), G(x)
    S, Y = [], []
    iterates, fh, gh, gammas, alphas, stats = [x.copy()], [f], [np.linalg.norm(g)], [], [], []
    log = lambda: stats.append((time.perf_counter() - t0, cnt["f"], cnt["g"], extra() if extra else 0))
    log()
    last_gamma = [1.0]

    def direction(g):
        q = g.copy()
        sig = [1.0 / (y @ s) for s, y in zip(S, Y)]
        alpha = [0.0] * len(S)
        for i in reversed(range(len(S))):
            alpha[i] = sig[i] * (S[i] @ q)
            q -= alpha[i] * Y[i]
        r = Minv(q)
        gam = 1.0
        if S:
            if precond is None or o.scale:
                s, y = S[-1], Y[-1]
                gam = (s @ y) / (y @ Minv(y))
        elif precond is None:
            gam = 1.0 / max(np.linalg.norm(g), 1e-12)      # first plain step: unit length
        last_gamma[0] = gam
        r = r * gam
        for i in range(len(S)):
            beta = sig[i] * (Y[i] @ r)
            r = r + (alpha[i] - beta) * S[i]
        return -r

    for k in range(o.max_iter):
        if gh[-1] < o.gtol:
            break
        if precond is not None and k > 0 and o.refresh_every and k % o.refresh_every == 0:
            precond.refresh(x)
        d = direction(g)
        if g @ d >= 0:                                      # not a descent direction: reset memory
            S.clear(); Y.clear()
            d = -Minv(g)
            last_gamma[0] = 1.0
        if o.max_step is not None:
            big = np.linalg.norm(d.reshape(-1, o.block), axis=1).max()
            if big > o.max_step:
                d = d * (o.max_step / big)
        res = line_search(F, G, x, d, gfk=g, old_fval=f, c1=o.c1, c2=o.c2, maxiter=25, amax=1.0)
        a = res[0]
        if a is None:                                       # fallback: Armijo backtracking
            a = 1.0
            while F(x + a * d) > f + o.c1 * a * (g @ d) and a > 1e-10:
                a *= 0.5
        x_new = x + a * d
        f_new, g_new = F(x_new), G(x_new)
        s, y = x_new - x, g_new - g
        sy = s @ y
        if o.damping:
            Bs = Mmul(s)
            sBs = s @ Bs
            if sy < o.damping_threshold * sBs:
                th = (1 - o.damping_threshold) * sBs / (sBs - sy)
                y = th * y + (1 - th) * Bs
                sy = s @ y
        if sy > 1e-12:
            S.append(s); Y.append(y)
            if len(S) > o.history:
                S.pop(0); Y.pop(0)
        x, f, g = x_new, f_new, g_new
        iterates.append(x.copy()); fh.append(f); gh.append(np.linalg.norm(g))
        gammas.append(last_gamma[0]); alphas.append(a); log()

    return Result(x=x, f=f, gn=gh[-1], iterates=iterates, f_hist=np.array(fh), gn_hist=np.array(gh),
                  gammas=gammas, alphas=alphas, stats=np.array(stats))


# =============================================================================
# Test problem: 2-D trajectory, acceleration smoothness  vs  SDF obstacle penalty
# =============================================================================
def make_sdf(circles):
    c = np.array([[cx, cy] for cx, cy, _ in circles])
    r = np.array([rr for _, _, rr in circles])

    def sdf(p):
        d = np.linalg.norm(p[:, None, :] - c[None, :, :], axis=2) - r[None, :]
        return d.min(axis=1)
    return sdf


class TrajectoryProblem:
    DEFAULT_CIRCLES = ((5.0, 0.15, 1.4), (7.8, -2.2, 0.9))

    def __init__(self, n_points=60, start=(0.0, 0.0), goal=(10.0, 0.0), circles=DEFAULT_CIRCLES,
                 w_acc=20.0, w_vel=0.0, w_obs=20.0, margin=0.5, sdf=None, w_jerk=0.0, init_path=None):
        if init_path is not None:                      # custom initial path (N x 2, endpoints included)
            init_path = np.asarray(init_path, float); n_points = len(init_path)
            start, goal = init_path[0], init_path[-1]
        self._init_path = init_path
        self.w_jerk = w_jerk
        self.N, self.n_free = n_points, n_points - 2
        self.p0, self.pN = np.array(start, float), np.array(goal, float)
        self.circles = list(circles)
        self.w_acc, self.w_vel, self.w_obs, self.margin = w_acc, w_vel, w_obs, margin
        self._sdf = sdf if sdf is not None else make_sdf(self.circles)   # any (n,2)->(n,) function
        self.D1, self.D2 = difference_matrices(n_points)
        self.H_s = smoothness_hessian(n_points, 2, w_vel, w_acc, w_jerk)
        self.D3 = third_difference(n_points) if w_jerk else None
        self.n_sdf = 0
        self.n_hv = 0

    @classmethod
    def from_continuum(cls, n_points, kappa, nu, **kw):
        """Discretization-consistent weights: w_acc = kappa/ds^3, w_obs = nu*ds (ds = straight-line spacing)."""
        start, goal = np.array(kw.get("start", (0, 0)), float), np.array(kw.get("goal", (10, 0)), float)
        ds = np.linalg.norm(goal - start) / (n_points - 1)
        return cls(n_points, w_acc=kappa / ds ** 3, w_obs=nu * ds, **kw)

    # ---- counting SDF
    def sdf(self, p):
        p = np.atleast_2d(p)
        self.n_sdf += len(p)
        return self._sdf(p)

    def sdf_grad(self, p, eps=1e-5):
        g = np.zeros_like(p)
        for d in range(2):
            e = np.zeros(2); e[d] = eps
            g[:, d] = (self.sdf(p + e) - self.sdf(p - e)) / (2 * eps)
        return g

    # ---- geometry
    def full_path(self, x):
        P = np.empty((self.N, 2)); P[0], P[-1] = self.p0, self.pN
        P[1:-1] = x.reshape(-1, 2)
        return P

    def init_guess(self):
        if self._init_path is not None:
            return self._init_path[1:-1].ravel().copy()
        t = np.linspace(0, 1, self.N)[1:-1, None]
        return (self.p0 + t * (self.pN - self.p0)).ravel()

    # ---- cost
    def f(self, x):
        P = self.full_path(x)
        pen = np.maximum(0.0, self.margin - self.sdf(x.reshape(-1, 2)))
        return (0.5 * self.w_vel * np.sum((self.D1 @ P) ** 2) + 0.5 * self.w_acc * np.sum((self.D2 @ P) ** 2)
                + (0.5 * self.w_jerk * np.sum((self.D3 @ P) ** 2) if self.w_jerk else 0.0)
                + 0.5 * self.w_obs * np.sum(pen ** 2))

    def grad_obs(self, x):
        pts = x.reshape(-1, 2)
        pen = np.maximum(0.0, self.margin - self.sdf(pts))
        return (-self.w_obs * pen[:, None] * self.sdf_grad(pts)).ravel()

    def grad(self, x):
        P = self.full_path(x)
        gs = (self.w_vel * (self.D1[:, 1:-1].T @ (self.D1 @ P)) + self.w_acc * (self.D2[:, 1:-1].T @ (self.D2 @ P)))
        if self.w_jerk:
            gs = gs + self.w_jerk * (self.D3[:, 1:-1].T @ (self.D3 @ P))
        return gs.ravel() + self.grad_obs(x)

    def hessp(self, x, v, eps=1e-6):
        """Hessian-vector product: exact smoothness part + central difference of the black-box obstacle gradient
        (2 obstacle-gradient evaluations = 10 SDF queries per waypoint)."""
        self.n_hv += 1
        nv = np.linalg.norm(v)
        if nv == 0:
            return np.zeros_like(v)
        h = eps / nv
        return self.H_s @ v + (self.grad_obs(x + h * v) - self.grad_obs(x - h * v)) / (2 * h)

    def reset_counts(self):
        self.n_sdf = 0
        self.n_hv = 0

    # ---- preconditioners
    def preconditioner(self, ridge=1e-2, kind="smooth"):
        if kind == "smooth":
            return Preconditioner(self.H_s, ridge)
        if kind == "gn":
            return GNPreconditioner(self, ridge)
        raise ValueError(kind)

    def hessian_fd(self, x, eps=1e-6):
        """Dense Hessian by central differences of the analytic gradient (for spectral analysis only)."""
        n = len(x); H = np.zeros((n, n))
        for i in range(n):
            d = np.zeros(n); d[i] = eps
            H[:, i] = (self.grad(x + d) - self.grad(x - d)) / (2 * eps)
        return 0.5 * (H + H.T)


class GNPreconditioner(Preconditioner):
    """Ablation only: M = H_s + w_obs * sum_active gs gs' + ridge*I, refreshed along the run."""

    def __init__(self, prob, ridge):
        self.prob = prob
        super().__init__(prob.H_s, ridge)

    def refresh(self, x):
        pr = self.prob
        pts = x.reshape(-1, 2)
        act = np.where(pr.margin - pr._sdf(pts) > 0)[0]
        H = self.H
        if len(act):
            gs = pr.sdf_grad(pts[act])
            rows, cols, vals = [], [], []
            for a, v in zip(act, gs):
                for i in range(2):
                    for j in range(2):
                        rows.append(2 * a + i); cols.append(2 * a + j); vals.append(pr.w_obs * v[i] * v[j])
            n = H.shape[0]
            H = H + sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
        self._factor(H)


# =============================================================================
if __name__ == "__main__":
    prob = TrajectoryProblem()
    x0 = prob.init_guess()
    for name, pc in (("plain L-BFGS", None), ("smoothness-preconditioned", prob.preconditioner(1e-2))):
        prob.reset_counts()
        r = lbfgs(prob.f, prob.grad, x0, precond=pc, opts=Options(history=4, max_iter=300, max_step=0.5, gtol=1e-4),
                  extra=lambda: prob.n_sdf)
        print(f"{name:28s} iters={len(r.iterates) - 1:4d}  f={r.f:.6f}  |g|={r.gn:.1e}  "
              f"f+g evals={int(r.stats[-1, 1] + r.stats[-1, 2])}  SDF queries={int(r.stats[-1, 3])}")
