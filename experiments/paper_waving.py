"""
The waving problem: a sharp angle (kink) in the path relaxes very slowly under L-BFGS with a smoothness penalty.

  w1 : pure smoothness relaxation of a V-shaped path (no obstacle)
  w2 : escaping an obstacle with a hard penalty, then relaxing the kink left at the margin
"""
import os
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path[:0] = [ROOT, _HERE]
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paper_experiments import OUT, RHO, TrajectoryProblem, jdump, run, work_to_target, reference_fstar
from smooth_lbfgs import Options, lbfgs


def inflections(prob, x, thr):
    P = prob.full_path(x); d2 = P[:-2, 1] - 2 * P[1:-1, 1] + P[2:, 1]
    s = np.sign(d2[np.abs(d2) >= thr]); return int(np.sum(s[1:] != s[:-1]))


def w1():
    prob = TrajectoryProblem(w_obs=0.0)                    # smoothness only
    t = np.linspace(0, 1, prob.N)[1:-1]
    apex = np.array([5.0, -1.8])
    P0 = np.where((t < 0.5)[:, None], prob.p0 + (t / 0.5)[:, None] * (apex - prob.p0),
                  apex + ((t - 0.5) / 0.5)[:, None] * (prob.pN - apex))
    x0 = P0.ravel(); f0 = prob.f(x0)
    cases = {"plain L-BFGS m=4": (None, 4), "plain L-BFGS m=20": (None, 20),
             "preconditioned, ridge 1e-2": (RHO, 4), "preconditioned, ridge 1e-4": (1e-4, 4), "preconditioned, ridge 1e-8": (1e-8, 4)}
    out, res = {}, {}
    thr = 1e-3
    print(f"kink relaxation, smoothness only (target f/f0 <= {thr}); f0 = {f0:.3f}")
    for n, (rho, m) in cases.items():
        pc = prob.preconditioner(rho) if rho else None
        r = lbfgs(prob.f, prob.grad, x0, precond=pc, opts=Options(history=m, max_iter=4000, max_step=None, gtol=1e-10),
                  extra=lambda: prob.n_sdf)
        fr = r.f_hist / f0; hit = np.where(fr <= thr)[0]
        infl = [inflections(prob, x, 1e-3) for x in r.iterates]
        out[n] = dict(iters=int(hit[0]) if len(hit) else None, evals=int(r.stats[hit[0], 1] + r.stats[hit[0], 2]) if len(hit) else None,
                      max_infl=int(max(infl)), total_iters=len(fr) - 1, final=float(fr[-1]))
        res[n] = r
        print(f"  {n:28s} iterations to f/f0<={thr}: {out[n]['iters']}  (evals {out[n]['evals']}) | max inflection points {out[n]['max_infl']} | final f/f0 {fr[-1]:.1e}")
    jdump(out, "w1.json")
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, n in zip(axs[:2], ("plain L-BFGS m=4", "preconditioned, ridge 1e-2")):
        r = res[n]
        for k in (0, 5, 20, 50, 100, 200):
            k = min(k, len(r.iterates) - 1); P = prob.full_path(r.iterates[k]); ax.plot(P[:, 0], P[:, 1], lw=1.1, label=f"it {k}")
        ax.set_title(n); ax.legend(fontsize=7); ax.set_ylim(-2, 0.4); ax.set_xlim(0, 10)
    for n, r in res.items():
        axs[2].semilogy(np.maximum(r.f_hist / f0, 1e-14), label=n)
    axs[2].set_xlim(0, 400); axs[2].set_xlabel("iteration"); axs[2].set_ylabel("f / f0"); axs[2].legend(fontsize=7); axs[2].grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_w1_kink.png", dpi=80)


def w2():
    out, curves = {}, {}
    print("escape from the obstacle with a hard penalty, then relax (cap 0.5, m=4)")
    print("w_obs | method                | iters to escape | iters after escape to gap<=1e-3 | max extra inflections after escape | iterations with extra inflections")
    for w_obs in (20.0, 200.0, 2000.0, 20000.0):
        prob = TrajectoryProblem(w_obs=w_obs)
        runs = {"plain L-BFGS": run(prob, dict(kind="plain", m=4), max_iter=8000),
                "preconditioned L-BFGS": run(prob, dict(kind="precond", m=4), max_iter=600)}
        fstar = min(r["f"].min() for r in runs.values())
        for n, r in runs.items():
            its = r["iterates"]
            pen = [np.max(np.maximum(0, prob.margin - prob._sdf(x.reshape(-1, 2)))) for x in its]
            esc = int(np.argmax(np.array(pen) <= 0.05 * prob.margin))
            thr = 1e-2 * max(np.abs((prob.full_path(its[-1])[:-2, 1] - 2 * prob.full_path(its[-1])[1:-1, 1] + prob.full_path(its[-1])[2:, 1])))
            infl = np.array([inflections(prob, x, thr) for x in its]); extra = np.maximum(0, infl - infl[-1])
            w = work_to_target(r, fstar); tail = (w["iters"] - esc) if w else None
            out[f"{w_obs:g}|{n}"] = dict(escape=esc, tail=tail, max_extra=int(extra[esc:].max()), n_extra=int((extra[esc:] > 0).sum()),
                                         reached=w is not None, total=len(its) - 1)
            curves[(w_obs, n)] = (np.maximum(r["f"] / fstar - 1, 1e-10), esc)
            print(f"{w_obs:6g} | {n:21s} | {esc:6d}          | {str(tail) if tail is not None else '>' + str(len(its) - 1):>8s}                        | {int(extra[esc:].max()):4d}                              | {int((extra[esc:] > 0).sum())}")
    jdump(out, "w2.json")
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    for ax, w_obs in zip(axs, (20.0, 200.0, 2000.0, 20000.0)):
        for n, c in (("plain L-BFGS", "C0"), ("preconditioned L-BFGS", "C3")):
            g, e = curves[(w_obs, n)]; ax.loglog(np.arange(len(g)) + 1, g, c, label=n); ax.axvline(e + 1, color=c, ls=":", lw=.8)
        ax.set_title(f"w_obs = {w_obs:g}  (dotted = escape)"); ax.set_xlabel("iteration"); ax.grid(alpha=.3, which="both")
    axs[0].set_ylabel("relative cost gap"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_w2_escape.png", dpi=80)




# ---------------------------------------------------------------------------------------------
def corner_path(n_left=30, n_right=30, s=10.0 / 59):
    """(-(n-1)s,0) ... (-s,0), (0,0), (0,2s), (0,4s), ... : horizontal spacing s, vertical spacing 2s."""
    left = [(-(n_left - 1 - i) * s, 0.0) for i in range(n_left)]
    right = [(0.0, 2 * s * (j + 1)) for j in range(n_right)]
    return np.array(left + right)


def w3():
    from smooth_lbfgs import TrajectoryProblem
    P0 = corner_path(); n_left = 30
    cases = {"A2": dict(w_acc=20.0, w_jerk=0.0), "J2": dict(w_acc=0.0, w_jerk=20.0)}
    methods = {"plain L-BFGS m=4": (None, 4), "plain L-BFGS m=20": (None, 20), "preconditioned m=4, ridge 1e-2": (1e-2, 4)}
    out, store = {}, {}
    print("corner example (left chain spacing s, right chain spacing 2s, smoothness only, no step cap)")
    for cname, kw in cases.items():
        prob = TrajectoryProblem(init_path=P0, w_obs=0.0, **kw)
        x0 = prob.init_guess(); f0 = prob.f(x0)
        for mname, (rho, m) in methods.items():
            pc = prob.preconditioner(rho) if rho else None
            r = lbfgs(prob.f, prob.grad, x0, precond=pc, opts=Options(history=m, max_iter=3000, max_step=None, gtol=1e-12))
            fr = r.f_hist / f0; hit = np.where(fr <= 1e-3)[0]
            Y = np.array([prob.full_path(x)[1:n_left, 1] for x in r.iterates])          # left chain y(k, i), i = 1..n_left-1
            dip = Y.min(axis=0)                                                           # deepest downward excursion per point
            front = np.array([int(np.argmin(y)) + 1 for y in Y[:200]])                    # index of most negative point
            neg = int(np.sum(Y.min(axis=0) < -1e-3))                                       # left-chain points that ever move downward
            out[f"{cname}|{mname}"] = dict(iters=int(hit[0]) if len(hit) else None, total=len(fr) - 1,
                                           deepest_dip=float(Y.min()), points_moving_down=neg, front_k10=int(front[min(10, len(front) - 1)]),
                                           front_k50=int(front[min(50, len(front) - 1)]), front_k150=int(front[min(150, len(front) - 1)]))
            store[(cname, mname)] = (Y, r)
            o = out[f"{cname}|{mname}"]
            print(f"  {cname} | {mname:32s} iters to f/f0<=1e-3: {str(o['iters']):>5s} | deepest downward excursion {o['deepest_dip']:+.3f} | left points that move down: {neg:2d} | most-negative point index at k=10/50/150: {o['front_k10']}/{o['front_k50']}/{o['front_k150']}")
    jdump(out, "w3.json")
    fig, axs = plt.subplots(2, 4, figsize=(19, 7))
    for row, cname in enumerate(cases):
        for col, mname in enumerate(("plain L-BFGS m=4", "preconditioned m=4, ridge 1e-2")):
            Y, r = store[(cname, mname)]; K = min(250, len(Y)); v = max(abs(Y[:K]).max(), 1e-6)
            ax = axs[row, 2 * col]
            im = ax.imshow(Y[:K].T, aspect="auto", origin="lower", cmap="RdBu", vmin=-v, vmax=v)
            ax.set_xlabel("iteration"); ax.set_ylabel("left-chain index (corner at top)"); ax.set_title(f"{cname}: y(i, k), {mname}", fontsize=9)
            fig.colorbar(im, ax=ax)
            ax = axs[row, 2 * col + 1]
            for k in (0, 3, 10, 30, 100):
                k = min(k, len(Y) - 1); ax.plot(np.arange(1, 30), Y[k], label=f"it {k}")
            ax.set_xlabel("left-chain index"); ax.set_ylabel("y"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_w3_corner.png", dpi=75)


def w3gif(max_iter=400, n_frames=70):
    """Animation of the corner example: plain L-BFGS (left) vs preconditioned L-BFGS (right).
    Top: the path.  Bottom: y-component of the second difference along the path (a corner is a spike, a wave is an alternating tail)."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from smooth_lbfgs import TrajectoryProblem
    prob = TrajectoryProblem(init_path=corner_path(), w_obs=0.0, w_acc=20.0)
    x0 = prob.init_guess(); o = Options(history=4, max_iter=max_iter, max_step=None, gtol=1e-12)
    runs = {"plain L-BFGS (m=4)": lbfgs(prob.f, prob.grad, x0, precond=None, opts=o),
            "preconditioned L-BFGS (m=4, ridge 1e-2)": lbfgs(prob.f, prob.grad, x0, precond=prob.preconditioner(1e-2), opts=o)}
    def dev(x):                                                          # y-component of the second difference along the path
        P = prob.full_path(x); return P[:-2, 1] - 2 * P[1:-1, 1] + P[2:, 1]
    frames = sorted({0} | {int(round(v)) for v in np.geomspace(1, max_iter, n_frames)})
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), gridspec_kw=dict(height_ratios=[1.3, 1]))
    arts = []
    for j, (name, r) in enumerate(runs.items()):
        ax = axs[0, j]; P = prob.full_path(x0)
        ax.plot([prob.p0[0], prob.pN[0]], [prob.p0[1], prob.pN[1]], "k--", lw=.8)
        ln, = ax.plot(P[:, 0], P[:, 1], ".-", ms=3, color="C0" if j == 0 else "C3")
        ax.set_aspect("equal"); ax.set_xlim(-5.5, 1.5); ax.set_ylim(-0.7, 10.5); ax.set_title(name, fontsize=10)
        ax2 = axs[1, j]; ax2.set_yscale("symlog", linthresh=1e-3); ax2.set_ylim(-0.6, 0.6); ax2.set_xlim(1, prob.N - 2)
        ax2.axhline(0, color="k", lw=.6); ax2.set_xlabel("point index (the corner is point 29)")
        ax2.set_ylabel("second difference of y (symlog)"); ax2.grid(alpha=.3, which="both")
        ln2, = ax2.plot(np.arange(1, prob.N - 1), dev(x0), color="C0" if j == 0 else "C3")
        tx = ax.text(0.03, 0.95, "", transform=ax.transAxes, va="top", fontsize=9)
        arts.append((r, ln, ln2, tx))
    fig.tight_layout()
    def upd(fi):
        k = frames[fi]
        for r, ln, ln2, tx in arts:
            kk = min(k, len(r.iterates) - 1); P = prob.full_path(r.iterates[kk])
            ln.set_data(P[:, 0], P[:, 1]); ln2.set_ydata(dev(r.iterates[kk]))
            tx.set_text(f"iteration {kk}   f/f0 = {r.f_hist[kk] / r.f_hist[0]:.1e}")
        return []
    FuncAnimation(fig, upd, frames=len(frames), interval=140).save(f"{OUT}/fig_w3_corner.gif", writer=PillowWriter(fps=8), dpi=65)
    print("saved", f"{OUT}/fig_w3_corner.gif")


def w2_plateau():
    """w_obs = 2000: the ridge 1e-2 run stalls just above the 1e-3 gap target; ridge 1e-3 reaches it."""
    prob = TrajectoryProblem(w_obs=2000.0)
    base = run(prob, dict(kind="precond", m=4), max_iter=4000); plain = run(prob, dict(kind="plain", m=4), max_iter=8000)
    fstar = min(base["f"].min(), plain["f"].min())
    print(f"ridge 1e-2: final gap {base['f'][-1] / fstar - 1:.2e}, |g| {base['gn'][-1]:.1e}, reached: {work_to_target(base, fstar)}")
    r = run(prob, dict(kind="precond", m=4, ridge=1e-3), max_iter=4000)
    print(f"ridge 1e-3: final gap {r['f'][-1] / min(fstar, r['f'].min()) - 1:.2e}, reached: {work_to_target(r, min(fstar, r['f'].min()))}")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
