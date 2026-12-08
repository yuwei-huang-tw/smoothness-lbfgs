"""
Newton-type baselines that use Hessian-vector products (Hv).

  Hv = exact H_s v + central difference of the black-box obstacle gradient  -> counted in SDF queries.
  Work column "evals" = #f + #grad + 2 * #Hv  (each Hv costs two obstacle-gradient evaluations).

  newton_cg_scipy   : scipy 'Newton-CG' (line-search truncated Newton, unpreconditioned)
  trust_ncg_scipy   : scipy 'trust-ncg'  (trust-region truncated Newton, unpreconditioned)
  trust_newton_pcg  : own trust-region Newton-CG (Steihaug-Toint) with the SAME smoothness preconditioner
                      M = H_s + rho I (trust region in the M-norm): the strongest Hv-based competitor.
"""
import time
import numpy as np
from scipy.optimize import minimize


def _pack(prob, f, gn, stats, xs):
    return dict(f=np.array(f), gn=np.array(gn), stats=np.array(stats), iterates=xs, gammas=[])


def run_scipy_newton(prob, x0, method, max_iter=300, gtol=1e-6):
    prob.reset_counts(); t0 = time.perf_counter()
    cnt = {"f": 0, "g": 0}
    def F(x): cnt["f"] += 1; return prob.f(x)
    def G(x): cnt["g"] += 1; return prob.grad(x)
    st = lambda: (time.perf_counter() - t0, cnt["f"], cnt["g"] + 2 * prob.n_hv, prob.n_sdf)
    stats, xs = [st()], [x0.copy()]
    def cb(xk, *a):
        stats.append(st()); xs.append(np.array(xk, copy=True))
    opts = dict(maxiter=max_iter, xtol=1e-12) if method == "Newton-CG" else dict(maxiter=max_iter, gtol=gtol)
    minimize(F, x0, jac=G, hessp=lambda x, v: prob.hessp(x, v), method=method, callback=cb, options=opts)
    prob.reset_counts()
    f = [prob.f(x) for x in xs]; gn = [np.linalg.norm(prob.grad(x)) for x in xs]
    return _pack(prob, f, gn, stats, xs)


def _steihaug(prob, x, g, precond, delta, tol, max_cg):
    Minv = precond.solve if precond else (lambda v: v)
    Mmul = precond.matvec if precond else (lambda v: v)
    p = np.zeros_like(g); Hp = np.zeros_like(g)
    r = g.copy(); z = Minv(r); d = -z; rz = r @ z
    def boundary(p, d):
        Md = Mmul(d); a = d @ Md; b = 2 * (p @ Md); c = p @ Mmul(p) - delta ** 2
        return (-b + np.sqrt(max(b * b - 4 * a * c, 0.0))) / (2 * a)
    for _ in range(max_cg):
        Hd = prob.hessp(x, d); dHd = d @ Hd
        if dHd <= 1e-14 * (d @ Mmul(d)):                      # non-positive curvature -> boundary
            t = boundary(p, d); return p + t * d, Hp + t * Hd, True
        a = rz / dHd; pn = p + a * d
        if np.sqrt(pn @ Mmul(pn)) >= delta:
            t = boundary(p, d); return p + t * d, Hp + t * Hd, True
        p, Hp = pn, Hp + a * Hd
        r = r + a * Hd; z = Minv(r); rzn = r @ z
        if np.sqrt(rzn) < tol:
            return p, Hp, False
        d = -z + (rzn / rz) * d; rz = rzn
    return p, Hp, False


def trust_newton_pcg(prob, x0, precond=None, max_iter=300, gtol=1e-6, delta0=1.0, delta_max=1e3, max_cg=200):
    prob.reset_counts(); t0 = time.perf_counter()
    nf = ng = 0
    if precond is not None:
        precond.refresh(x0)
    x = x0.copy(); f = prob.f(x); nf += 1; g = prob.grad(x); ng += 1
    delta = delta0
    st = lambda: (time.perf_counter() - t0, nf, ng + 2 * prob.n_hv, prob.n_sdf)
    stats, xs, fs, gns = [st()], [x.copy()], [f], [np.linalg.norm(g)]
    Minv = precond.solve if precond else (lambda v: v)
    for k in range(max_iter):
        gn = np.linalg.norm(g)
        if gn < gtol:
            break
        tol = min(0.5, np.sqrt(gn)) * np.sqrt(g @ Minv(g))
        p, Hp, onb = _steihaug(prob, x, g, precond, delta, tol, max_cg)
        pred = -(g @ p + 0.5 * p @ Hp)
        xn = x + p; fn = prob.f(xn); nf += 1
        rho = (f - fn) / pred if pred > 0 else -1.0
        if rho < 0.25:
            delta *= 0.25
        elif rho > 0.75 and onb:
            delta = min(2 * delta, delta_max)
        if rho > 1e-4:
            x, f = xn, fn; g = prob.grad(x); ng += 1
        xs.append(x.copy()); fs.append(f); gns.append(np.linalg.norm(g)); stats.append(st())
    return _pack(prob, fs, gns, stats, xs)
