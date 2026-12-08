"""
Preconditioned L-BFGS (short history) vs plain L-BFGS
on a trajectory problem with two opposing forces:

    f(x) = f_smooth(x) + f_obstacle(x)

  * f_smooth   : quadratic (velocity + acceleration penalty) -> Hessian KNOWN, constant, banded
  * f_obstacle : penalty on an SDF field -> only gradient (SDF may be anything locally differentiable)

Idea (option 1): put the known smoothness Hessian into H0 = M^-1 so the stiff
direction never has to be remembered by the few stored (s, y) pairs.

Usage:
    python precond_lbfgs_traj.py                 # show interactive animation
    python precond_lbfgs_traj.py --save out.gif  # save GIF (no window)
"""
import argparse
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.optimize import line_search

warnings.filterwarnings("ignore", message="The line search algorithm did not converge")


# ----------------------------------------------------------------------------
# Tunable parameters
# ----------------------------------------------------------------------------
@dataclass
class Config:
    # --- problem ---
    n_points: int = 60              # waypoints incl. fixed start/goal
    start: tuple = (0.0, 0.0)
    goal: tuple = (10.0, 0.0)
    w_vel: float = 0.0              # weight on sum |p_{i+1}-p_i|^2
    w_acc: float = 20.0             # weight on sum |p_{i+1}-2p_i+p_{i-1}|^2
    w_obs: float = 20.0             # obstacle penalty weight (balance vs w_acc!)
    margin: float = 0.5             # desired clearance from obstacle surface
    # circles (cx, cy, r) -- the SDF is built from these, but you can replace sdf()
    obstacles: list = field(default_factory=lambda: [
        (5.0, 0.15, 1.4),
        (7.8, -2.2, 0.9),
    ])

    # --- optimizer ---
    history: int = 4                # L-BFGS memory m (short on purpose)
    max_iter: int = 120
    gtol: float = 1e-6
    use_powell_damping: bool = True
    damping_threshold: float = 0.2  # Powell: damp if s'y < thr * s'Bs
    scale_precond_h0: bool = False  # H0 = gamma*M^-1 with gamma = s'y / y'M^-1 y ; False -> gamma = 1
    obs_iso_frac: float = 0.0       # obstacle block in M = w_obs*(gs gs^T + obs_iso_frac*I): 0 = pure Gauss-Newton, larger = robust to rotating normals
    obs_in_M: bool = True           # add Gauss-Newton obstacle curvature  w_obs * gs gs^T  to M
    refresh_M_every: int = 5        # re-factorize M this often (pairs stay valid, see notes)
    cap_mode: str = "scale"          # "lm": raise a Levenberg-Marquardt shift lambda in (M+lambda I)^-1 until the step fits max_step
                                    # "scale": just rescale the whole step (old behaviour)
    lm_growth: float = 4.0          # lambda multiplier per trial
    lm_start: float = 1.0           # first non-zero lambda to try
    max_step: float = 0.5           # trust-region-like cap: max waypoint displacement per iteration
    ridge: float = 1e-3             # M = H_smooth + ridge*I (keeps M positive definite)
    wolfe_c1: float = 1e-4
    wolfe_c2: float = 0.9

    # --- animation ---
    ghost_trails: int = 8           # how many previous iterates to draw faded
    fps: int = 8
    dpi: int = 80


# ----------------------------------------------------------------------------
# SDF field (replace with your own: any function (n,2)->(n,) that is locally differentiable)
# ----------------------------------------------------------------------------
def make_sdf(circles):
    c = np.array([[cx, cy] for cx, cy, _ in circles])
    r = np.array([rr for _, _, rr in circles])

    def sdf(p):
        p = np.atleast_2d(p)
        d = np.linalg.norm(p[:, None, :] - c[None, :, :], axis=2) - r[None, :]
        return d.min(axis=1)
    return sdf


def sdf_grad(sdf, p, eps=1e-5):
    """Central finite-difference gradient of the SDF, so any black-box SDF works."""
    g = np.zeros_like(p)
    for d in range(2):
        e = np.zeros(2)
        e[d] = eps
        g[:, d] = (sdf(p + e) - sdf(p - e)) / (2 * eps)
    return g


# ----------------------------------------------------------------------------
# Trajectory problem
# ----------------------------------------------------------------------------
class TrajectoryProblem:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        N = cfg.n_points
        self.N = N
        self.n_free = N - 2
        self.p0 = np.array(cfg.start, float)
        self.pN = np.array(cfg.goal, float)
        self._sdf_raw = make_sdf(cfg.obstacles)
        self.reset_counts()

        # finite-difference operators on the FULL path (endpoints included)
        D1 = sp.diags([-1.0, 1.0], [0, 1], shape=(N - 1, N), format="csr")
        D2 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(N - 2, N), format="csr")
        self.D1, self.D2 = D1, D2
        D1i, D2i = D1[:, 1:-1], D2[:, 1:-1]
        # known, constant Hessian of the smoothness term (per coordinate), lifted to the 2n system
        H = cfg.w_vel * (D1i.T @ D1i) + cfg.w_acc * (D2i.T @ D2i)
        self.H_smooth = H.tocsc()
        self.H_smooth_full = sp.kron(self.H_smooth, sp.identity(2), format="csc")
        self.lam = 0.0
        self.refresh_M(self.init_guess())

    def refresh_M(self, x):
        """M = H_smooth (exact, constant) + Gauss-Newton obstacle part (active waypoints) + ridge."""
        cfg = self.cfg
        M = self.H_smooth_full + cfg.ridge * sp.identity(2 * self.n_free, format="csc")
        if cfg.obs_in_M:
            pts = x.reshape(-1, 2)
            act = np.where(cfg.margin - self.sdf(pts) > 0)[0]
            if len(act):
                gs = sdf_grad(self.sdf, pts[act])
                blocks = [cfg.w_obs * (np.outer(v, v) + cfg.obs_iso_frac * np.eye(2)) for v in gs]
                B = sp.lil_matrix((2 * self.n_free, 2 * self.n_free))
                for i, blk in zip(act, blocks):
                    B[2 * i:2 * i + 2, 2 * i:2 * i + 2] = blk
                M = M + B.tocsc()
        self.M_base = M.tocsc()
        self.set_shift(self.lam)

    def set_shift(self, lam):
        """Use M = M_base + lam*I (Levenberg-Marquardt damping). Cheap: banded sparse LU."""
        self.lam = lam
        self.M = (self.M_base + lam * sp.identity(2 * self.n_free, format="csc")).tocsc() if lam > 0 else self.M_base
        self.M_lu = splu(self.M)

    # --- work counters (what you would pay for with an expensive SDF)
    def reset_counts(self):
        self.n_f = self.n_g = self.n_sdf = 0

    def sdf(self, p):
        p = np.atleast_2d(p)
        self.n_sdf += len(p)          # number of SDF point queries
        return self._sdf_raw(p)

    # --- helpers
    def full_path(self, x):
        P = np.empty((self.N, 2))
        P[0], P[-1] = self.p0, self.pN
        P[1:-1] = x.reshape(-1, 2)
        return P

    def init_guess(self):
        t = np.linspace(0, 1, self.N)[1:-1, None]
        return (self.p0 + t * (self.pN - self.p0)).ravel()

    # --- cost pieces
    def f_smooth(self, x):
        P = self.full_path(x)
        c = self.cfg
        return 0.5 * c.w_vel * np.sum((self.D1 @ P) ** 2) + 0.5 * c.w_acc * np.sum((self.D2 @ P) ** 2)

    def g_smooth(self, x):
        P = self.full_path(x)
        c = self.cfg
        g = c.w_vel * (self.D1[:, 1:-1].T @ (self.D1 @ P)) + c.w_acc * (self.D2[:, 1:-1].T @ (self.D2 @ P))
        return g.ravel()

    def f_obs(self, x):
        pts = x.reshape(-1, 2)
        pen = np.maximum(0.0, self.cfg.margin - self.sdf(pts))
        return 0.5 * self.cfg.w_obs * np.sum(pen ** 2)

    def g_obs(self, x):
        pts = x.reshape(-1, 2)
        pen = np.maximum(0.0, self.cfg.margin - self.sdf(pts))
        return (-self.cfg.w_obs * pen[:, None] * sdf_grad(self.sdf, pts)).ravel()

    def f(self, x):
        self.n_f += 1
        return self.f_smooth(x) + self.f_obs(x)

    def grad(self, x):
        self.n_g += 1
        return self.g_smooth(x) + self.g_obs(x)

    # --- preconditioner / Hessian model
    def apply_Minv(self, v):
        return self.M_lu.solve(v)

    def apply_M(self, v):
        return self.M @ v


# ----------------------------------------------------------------------------
# L-BFGS with pluggable H0
# ----------------------------------------------------------------------------
def lbfgs(prob, x0, cfg, preconditioned):
    ident = lambda v: v
    Minv = prob.apply_Minv if preconditioned else ident
    Mmul = prob.apply_M if preconditioned else ident

    x = x0.copy()
    prob.reset_counts(); t0 = time.perf_counter()
    if preconditioned:
        prob.refresh_M(x)                    # (re)factorization is part of the method's cost
    f, g = prob.f(x), prob.grad(x)
    stats, raws, alphas, shifts, gammas = [], [], [], [], []
    log = lambda: stats.append((time.perf_counter() - t0, prob.n_f, prob.n_g, prob.n_sdf))
    log()
    S, Y = [], []
    iters, fs, gns = [x.copy()], [f], [np.linalg.norm(g)]

    lastg = {"g": 1.0}

    def direction(g):
        lastg["g"] = 1.0
        q = g.copy()
        rho = [1.0 / (y @ s) for s, y in zip(S, Y)]
        alpha = [0.0] * len(S)
        for i in reversed(range(len(S))):
            alpha[i] = rho[i] * (S[i] @ q)
            q -= alpha[i] * Y[i]
        r = Minv(q)
        # scaling gamma:  preconditioned -> optional;  plain -> always (standard L-BFGS)
        if S and (cfg.scale_precond_h0 or not preconditioned):
            s, y = S[-1], Y[-1]
            lastg["g"] = (s @ y) / (y @ Minv(y))
            r *= lastg["g"]
        elif not S and not preconditioned:
            r *= 1.0 / max(np.linalg.norm(g), 1e-12)   # first plain step: unit-length move
        for i in range(len(S)):
            beta = rho[i] * (Y[i] @ r)
            r += (alpha[i] - beta) * S[i]
        return -r

    for k in range(cfg.max_iter):
        if gns[-1] < cfg.gtol:
            break
        if preconditioned and cfg.obs_in_M and k > 0 and k % cfg.refresh_M_every == 0:
            prob.refresh_M(x)                # old (s,y) pairs remain valid secant pairs
        d = direction(g)
        if g @ d >= 0:                       # not a descent direction -> reset memory
            S.clear(); Y.clear()
            d = -Minv(g)
        gammas.append(lastg["g"])
        raws.append(d.copy())               # uncapped direction (for diagnostics)
        maxmove = lambda v: np.linalg.norm(v.reshape(-1, 2), axis=1).max()
        big = maxmove(d)
        if preconditioned and cfg.cap_mode == "lm":
            # start from the previous lambda / growth, raise only until the step fits (no sticky large lambda)
            lam = prob.lam / cfg.lm_growth
            lam = lam if lam >= cfg.lm_start else 0.0
            if lam != prob.lam:
                prob.set_shift(lam)
                d = direction(g)
                big = maxmove(d)
            for _ in range(16):
                if big <= cfg.max_step or g @ d >= 0:
                    break
                lam = max(lam * cfg.lm_growth, cfg.lm_start)
                prob.set_shift(lam)
                d = direction(g)
                big = maxmove(d)
            shifts.append(prob.lam)
            if g @ d >= 0:
                S.clear(); Y.clear(); d = -Minv(g); big = maxmove(d)
        if big > cfg.max_step:               # hard cap (also the "scale" mode)
            d *= cfg.max_step / big

        res = line_search(prob.f, prob.grad, x, d, gfk=g, old_fval=f,
                          c1=cfg.wolfe_c1, c2=cfg.wolfe_c2, maxiter=25, amax=1.0)  # amax=1: never extrapolate past the capped step
        a = res[0]
        if a is None:                        # fallback: backtracking Armijo
            a = 1.0
            while prob.f(x + a * d) > f + cfg.wolfe_c1 * a * (g @ d) and a > 1e-10:
                a *= 0.5
        alphas.append(a)
        x_new = x + a * d
        f_new, g_new = prob.f(x_new), prob.grad(x_new)

        s, y = x_new - x, g_new - g
        sy = s @ y
        if cfg.use_powell_damping:
            Bs = Mmul(s)
            sBs = s @ Bs
            if sy < cfg.damping_threshold * sBs:
                theta = (1 - cfg.damping_threshold) * sBs / (sBs - sy)
                y = theta * y + (1 - theta) * Bs
                sy = s @ y
        if sy > 1e-12:
            S.append(s); Y.append(y)
            if len(S) > cfg.history:
                S.pop(0); Y.pop(0)

        x, f, g = x_new, f_new, g_new
        iters.append(x.copy()); fs.append(f); gns.append(np.linalg.norm(g)); log()

    return dict(iters=iters, f=np.array(fs), gn=np.array(gns), stats=np.array(stats), raw_dirs=raws, alphas=alphas, shifts=shifts, gammas=gammas)


# ----------------------------------------------------------------------------
# Animation
# ----------------------------------------------------------------------------
def animate(prob, runs, cfg, save=None):
    import matplotlib
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle

    names = list(runs.keys())
    n_frames = max(len(r["iters"]) for r in runs.values())

    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    axg = fig.add_subplot(gs[1, :])

    # SDF background
    allP = np.vstack([prob.full_path(r["iters"][-1]) for r in runs.values()])
    ylo = max(-8.0, min(-3.0, allP[:, 1].min() - 0.5))
    yhi = min(8.0, max(3.0, allP[:, 1].max() + 0.5))
    xs = np.linspace(-0.5, 10.5, 300)
    ys = np.linspace(ylo, yhi, 200)
    X, Y = np.meshgrid(xs, ys)
    Z = prob.sdf(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)

    lines, ghosts, dots, titles = [], [], [], []
    for ax, name in zip(axes, names):
        ax.contourf(X, Y, Z, levels=np.linspace(-1.5, 3, 30), cmap="coolwarm", alpha=0.45)
        ax.contour(X, Y, Z, levels=[0.0], colors="k", linewidths=1.5)
        ax.contour(X, Y, Z, levels=[cfg.margin], colors="k", linewidths=0.8, linestyles="--")
        ax.set_aspect("equal")
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(ylo, yhi)
        ax.plot(*prob.p0, "go", ms=8)
        ax.plot(*prob.pN, "r*", ms=12)
        gl = [ax.plot([], [], "-", color="C0", lw=1.2, alpha=0.0)[0] for _ in range(cfg.ghost_trails)]
        ln, = ax.plot([], [], "-o", color="C3" if "Precond" in name else "C0", ms=3, lw=2)
        ghosts.append(gl); lines.append(ln)
        titles.append(ax.set_title(name))

    fmin = min(r["f"].min() for r in runs.values())
    for (name, r), col in zip(runs.items(), ["C0", "C3"]):
        axg.semilogy(np.arange(len(r["gn"])), r["gn"], color=col, alpha=0.15)
    gl_lines = [axg.semilogy([], [], color=c, lw=2, label=n)[0] for n, c in zip(names, ["C0", "C3"])]
    axg.set_xlim(0, n_frames)
    axg.set_ylim(min(r["gn"].min() for r in runs.values()) / 3,
                 max(r["gn"].max() for r in runs.values()) * 3)
    axg.set_xlabel("iteration")
    axg.set_ylabel("|grad|")
    axg.legend(loc="upper right")
    axg.grid(alpha=0.3, which="both")
    fig.suptitle(f"L-BFGS history m={cfg.history}:  plain  vs  preconditioned with smoothness Hessian", fontsize=13)
    fig.tight_layout()

    def update(k):
        artists = []
        for i, (name, r) in enumerate(runs.items()):
            kk = min(k, len(r["iters"]) - 1)
            P = prob.full_path(r["iters"][kk])
            lines[i].set_data(P[:, 0], P[:, 1])
            for j, gl in enumerate(ghosts[i]):
                idx = kk - 1 - j
                if idx >= 0:
                    Pg = prob.full_path(r["iters"][idx])
                    gl.set_data(Pg[:, 0], Pg[:, 1])
                    gl.set_alpha(0.5 * (1 - j / cfg.ghost_trails))
                else:
                    gl.set_data([], [])
            titles[i].set_text(f"{name}   iter {kk}   f = {r['f'][kk]:.4g}   |g| = {r['gn'][kk]:.2e}")
            gl_lines[i].set_data(np.arange(kk + 1), r["gn"][:kk + 1])
            artists += [lines[i], gl_lines[i], *ghosts[i]]
        return artists

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / cfg.fps, blit=False)
    if save:
        anim.save(save, writer=PillowWriter(fps=cfg.fps), dpi=cfg.dpi)
        print("saved", save)
    else:
        plt.show()
    return anim


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=None, help="save animation to this .gif instead of showing")
    ap.add_argument("--history", type=int, default=None)
    ap.add_argument("--w_acc", type=float, default=None)
    ap.add_argument("--w_obs", type=float, default=None)
    ap.add_argument("--max_iter", type=int, default=None)
    ap.add_argument("--max_step", type=float, default=None)
    ap.add_argument("--no_obs_in_M", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    for k in ("history", "w_acc", "w_obs", "max_iter", "max_step"):
        if getattr(args, k) is not None:
            setattr(cfg, k, getattr(args, k))

    if args.no_obs_in_M:
        cfg.obs_in_M = False
    prob = TrajectoryProblem(cfg)
    x0 = prob.init_guess()

    runs = {
        f"Plain L-BFGS (m={cfg.history})": lbfgs(prob, x0, cfg, preconditioned=False),
        f"Precond L-BFGS (m={cfg.history})": lbfgs(prob, x0, cfg, preconditioned=True),
    }
    for n, r in runs.items():
        print(f"{n:28s} iters={len(r['iters']) - 1:4d}  f={r['f'][-1]:.6g}  |g|={r['gn'][-1]:.2e}")

    animate(prob, runs, cfg, save=args.save)


if __name__ == "__main__":
    main()
