"""
Experiment suite for the paper.  Each experiment writes JSON + figure into ./paper/.

    python experiments/paper_experiments.py e1            # main convergence comparison (two obstacle stiffnesses)
    python experiments/paper_experiments.py e3            # ridge sweep: locality / well-behavedness / speed
    python experiments/paper_experiments.py scenes 0 10   # random scenes (seeds 0..9): comparison + ablation
    python experiments/paper_experiments.py agg           # aggregate the random-scene results into tables
    python experiments/paper_experiments.py e5            # memory sweep
    python experiments/paper_experiments.py e6            # mesh refinement
    python experiments/paper_experiments.py e7            # spectra of M^-1 H
    python experiments/paper_experiments.py snap          # trajectory snapshots
    python experiments/paper_experiments.py zero_memory   # preconditioned gradient descent (m = 0)
"""
import os
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path[:0] = [ROOT, _HERE]
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sl
from scipy.optimize import minimize

from smooth_lbfgs import (Options, TrajectoryProblem, lbfgs, ridge_for_length)

OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)
TOL = 1e-3          # relative cost-gap target
RHO = 1e-2          # default ridge  (ell = 9.5 waypoints at w_acc = 20)


# --------------------------------------------------------------------------- helpers
def run_scipy(prob, x0, m, max_iter):
    prob.reset_counts()
    t0 = time.perf_counter()
    stats, xs = [(0.0, 0, 0, 0)], [x0.copy()]
    cnt = {"f": 0, "g": 0}

    def F(x):
        cnt["f"] += 1
        return prob.f(x)

    def G(x):
        cnt["g"] += 1
        return prob.grad(x)

    def cb(xk):
        stats.append((time.perf_counter() - t0, cnt["f"], cnt["g"], prob.n_sdf))
        xs.append(np.array(xk, copy=True))
    minimize(F, x0, jac=G, method="L-BFGS-B", callback=cb,
             options=dict(maxcor=m, maxiter=max_iter, gtol=1e-6, ftol=0.0, maxls=25))
    prob.reset_counts()
    f = np.array([prob.f(x) for x in xs]); gn = np.array([np.linalg.norm(prob.grad(x)) for x in xs])
    return dict(f=f, gn=gn, stats=np.array(stats), iterates=xs, gammas=[])


import time  # noqa: E402


def run(prob, spec, x0=None, max_iter=300):
    """spec: kind = plain | scipy | precond ; m ; ridge ; scale ; damping ; pc ; max_step"""
    x0 = prob.init_guess() if x0 is None else x0
    prob.reset_counts()
    kind = spec["kind"]
    if kind == "scipy":
        return run_scipy(prob, x0, spec["m"], max_iter)
    pc = None
    if kind == "precond":
        pc = prob.preconditioner(spec.get("ridge", RHO), spec.get("pc", "smooth"))
    o = Options(history=spec["m"], max_iter=max_iter, max_step=spec.get("max_step", 0.5),
                scale=spec.get("scale", True), damping=spec.get("damping", False), gtol=spec.get("gtol", 1e-6))
    r = lbfgs(prob.f, prob.grad, x0, precond=pc, opts=o, extra=lambda: prob.n_sdf)
    return dict(f=r.f_hist, gn=r.gn_hist, stats=r.stats, iterates=r.iterates, gammas=r.gammas)


def path_metrics(prob, iterates):
    folds, turn = 0, 0.0
    for x in iterates:
        d = np.diff(prob.full_path(x), axis=0)
        folds = max(folds, int(np.sum(d[:, 0] <= 0)))
        a = np.arctan2(d[:, 1], d[:, 0])
        turn = max(turn, np.degrees(np.abs(np.angle(np.exp(1j * np.diff(a)))).max()))
    return folds, turn


def reference_fstar(prob, max_iter=1200):
    r = run(prob, dict(kind="precond", m=20, ridge=RHO, max_step=0.5, gtol=1e-9), max_iter=max_iter)
    return float(r["f"].min())


def work_to_target(res, fstar, tol=TOL):
    hit = np.where(res["f"] <= fstar * (1 + tol))[0]
    if not len(hit):
        return None
    k = int(hit[0]); st = res["stats"][k]
    return dict(iters=k, evals=int(st[1] + st[2]), sdf=int(st[3]), ms=float(st[0] * 1e3))


def jdump(obj, name):
    with open(os.path.join(OUT, name), "w") as fh:
        json.dump(obj, fh, indent=1)


def jload(name):
    with open(os.path.join(OUT, name)) as fh:
        return json.load(fh)


METHODS = {
    "plain m=4": dict(kind="plain", m=4),
    "plain m=20": dict(kind="plain", m=20),
    "SciPy L-BFGS-B m=4": dict(kind="scipy", m=4),
    "proposed m=4": dict(kind="precond", m=4),
}


# --------------------------------------------------------------------------- E1
E1_METHODS = {   # name -> (spec, max_iter)
    "plain m=4": (dict(kind="plain", m=4), 6000),
    "plain m=20": (dict(kind="plain", m=20), 6000),
    "SciPy L-BFGS-B m=4": (dict(kind="scipy", m=4), 20000),
    "SciPy L-BFGS-B m=20": (dict(kind="scipy", m=20), 20000),
    "proposed m=4": (dict(kind="precond", m=4), 600),
    "proposed m=20": (dict(kind="precond", m=20), 600),
}


def e1():
    fig, axs = plt.subplots(2, 3, figsize=(16, 7.5))
    allres = {}
    for row, w_obs in enumerate((20.0, 200.0)):
        prob = TrajectoryProblem(w_obs=w_obs)
        res = {n: run(prob, s, max_iter=mi) for n, (s, mi) in E1_METHODS.items()}
        fstar = min(r["f"].min() for r in res.values())          # best cost found by any run
        tab = {}
        for n, r in res.items():
            w = work_to_target(r, fstar)
            tab[n] = dict(reached=w, final_gap=float(r["f"][-1] / fstar - 1), final_gn=float(r["gn"][-1]),
                          total_iters=len(r["f"]) - 1, ms_per_iter=float(r["stats"][-1, 0] * 1e3 / max(len(r["f"]) - 1, 1)))
            gap = np.maximum(r["f"] / fstar - 1, 1e-9)
            axs[row, 0].loglog(np.arange(len(gap)) + 1, gap, label=n)
            axs[row, 1].loglog(np.maximum(r["stats"][:, 3], 1), gap, label=n)
            axs[row, 2].loglog(np.arange(len(gap)) + 1, np.maximum(r["gn"], 1e-12), label=n)
        allres[f"w_obs={w_obs:g}"] = dict(fstar=fstar, table=tab)
        for c, (xl, yl) in enumerate((("iteration", "relative cost gap"), ("SDF point queries", "relative cost gap"),
                                      ("iteration", "|grad|"))):
            axs[row, c].set_xlabel(xl); axs[row, c].set_ylabel(yl); axs[row, c].grid(alpha=.3, which="both")
        axs[row, 0].axhline(TOL, color="k", ls=":", lw=.8)
        axs[row, 0].set_title(f"w_obs = {w_obs:g}")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e1_convergence.png"), dpi=80)
    jdump(allres, "e1.json")
    for k, v in allres.items():
        print(f"\n{k}   f* = {v['fstar']:.6f}   (target: relative gap <= {TOL})")
        for n, t in v["table"].items():
            r = t["reached"]
            s = (f"iters {r['iters']:5d} evals {r['evals']:6d} SDF {r['sdf']:8d} time {r['ms']:7.1f} ms" if r else
                 f"NOT reached in {t['total_iters']} iterations")
            print(f"  {n:22s} {s} | final gap {t['final_gap']:.1e} |g| {t['final_gn']:.1e} | {t['ms_per_iter']:.2f} ms/iter")


# --------------------------------------------------------------------------- E3 ridge sweep
def e3():
    out = []
    prob = TrajectoryProblem()
    fstar = reference_fstar(prob)
    print("ridge   ell(wp) | step | iters->gap  evals  | max turn  folds | final |g|")
    for rho in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        ell = (4 * prob.w_acc / rho) ** 0.25
        for step in (0.5, 0.1):
            r = run(prob, dict(kind="precond", m=4, ridge=rho, max_step=step), max_iter=400)
            w = work_to_target(r, fstar); fo, tu = path_metrics(prob, r["iterates"])
            out.append(dict(rho=rho, ell=ell, step=step, work=w, folds=fo, turn=tu, gn=float(r["gn"][-1])))
            ws = f"{w['iters']:4d} {w['evals']:6d}" if w else "  >400      -"
            print(f"{rho:6.0e} {ell:7.1f} | {step:4.1f} | {ws}  | {tu:7.1f} {fo:5d} | {r['gn'][-1]:.1e}")
    jdump(out, "e3.json")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for step, mk in ((0.5, "o-"), (0.1, "s--")):
        pts = [o for o in out if o["step"] == step]
        axs[0].loglog([o["rho"] for o in pts], [o["turn"] for o in pts], mk, label=f"max_step={step}")
        axs[1].semilogx([o["rho"] for o in pts], [o["work"]["iters"] if o["work"] else np.nan for o in pts], mk,
                        label=f"max_step={step}")
    axs[0].set_xlabel("ridge rho"); axs[0].set_ylabel("max turning angle between segments (deg)")
    axs[1].set_xlabel("ridge rho"); axs[1].set_ylabel(f"iterations to relative gap {TOL}")
    for a in axs:
        a.grid(alpha=.3, which="both"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e3_ridge.png"), dpi=80)


# --------------------------------------------------------------------------- random scenes (E4 + ablation)
def random_scene(seed, margin=0.5):
    rng = np.random.default_rng(seed)
    while True:
        k = int(rng.integers(2, 4))
        cs = [(rng.uniform(2.5, 7.5), rng.uniform(-2.0, 2.0), rng.uniform(0.7, 1.3)) for _ in range(k)]
        gaps_ok = all(np.hypot(a[0] - b[0], a[1] - b[1]) - a[2] - b[2] >= 2.4 * margin
                      for i, a in enumerate(cs) for b in cs[i + 1:])
        hits = any(abs(c[1]) < c[2] + margin for c in cs)
        ends_ok = all(np.hypot(c[0], c[1]) > c[2] + margin + 0.5 and np.hypot(c[0] - 10, c[1]) > c[2] + margin + 0.5
                      for c in cs)
        if gaps_ok and hits and ends_ok:
            return tuple(cs)


SCENE_METHODS = {
    "plain m=4": dict(kind="plain", m=4),
    "plain m=20": dict(kind="plain", m=20),
    "SciPy L-BFGS-B m=4": dict(kind="scipy", m=4),
    "proposed m=4": dict(kind="precond", m=4),
    "proposed, no gamma scaling": dict(kind="precond", m=4, scale=False),
    "proposed + Powell damping": dict(kind="precond", m=4, damping=True),
    "proposed + obstacle GN term in M": dict(kind="precond", m=4, pc="gn"),
    "plain m=4, max_step 0.1": dict(kind="plain", m=4, max_step=0.1),
    "proposed m=4, max_step 0.1": dict(kind="precond", m=4, max_step=0.1),
}


def scenes(a, b):
    path = "scenes.json"
    db = jload(path) if os.path.exists(os.path.join(OUT, path)) else {}
    for seed in range(a, b):
        circles = random_scene(seed)
        prob = TrajectoryProblem(circles=circles)
        res = {n: run(prob, s, max_iter=300) for n, s in SCENE_METHODS.items()}
        fstar = min(reference_fstar(prob), min(r["f"].min() for r in res.values()))
        rec = {}
        for n, r in res.items():
            fo, tu = path_metrics(prob, r["iterates"])
            rec[n] = dict(work=work_to_target(r, fstar), final_ratio=float(r["f"][-1] / fstar), gn=float(r["gn"][-1]),
                          folds=fo, turn=tu)
        db[str(seed)] = dict(circles=circles, fstar=fstar, res=rec)
        jdump(db, path)
        print("scene", seed, "done", flush=True)


def agg():
    db = jload("scenes.json")
    seeds = sorted(db, key=int)
    print(f"{len(seeds)} random scenes; target = relative cost gap <= {TOL} within 300 iterations\n")
    hdr = f"{'method':36s} {'success':>8s} {'med iters':>9s} {'med evals':>9s} {'med SDF':>9s} {'med final f/f*':>14s} {'med max-turn':>12s} {'scenes w/ folds':>15s}"
    print(hdr); print("-" * len(hdr))
    table = {}
    for n in SCENE_METHODS:
        recs = [db[s]["res"][n] for s in seeds]
        ok = [r["work"] for r in recs if r["work"]]
        row = dict(success=len(ok) / len(recs),
                   iters=float(np.median([w["iters"] for w in ok])) if ok else None,
                   evals=float(np.median([w["evals"] for w in ok])) if ok else None,
                   sdf=float(np.median([w["sdf"] for w in ok])) if ok else None,
                   final_ratio=float(np.median([r["final_ratio"] for r in recs])),
                   turn=float(np.median([r["turn"] for r in recs])),
                   folds=sum(r["folds"] > 0 for r in recs) / len(recs))
        table[n] = row
        f = lambda v, fmt: "-" if v is None else format(v, fmt)
        print(f"{n:36s} {row['success'] * 100:7.0f}% {f(row['iters'], '9.0f'):>9s} {f(row['evals'], '9.0f'):>9s} "
              f"{f(row['sdf'], '9.0f'):>9s} {row['final_ratio']:14.4f} {row['turn']:11.1f}° {row['folds'] * 100:14.0f}%")
    jdump(table, "scenes_table.json")
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    names = list(SCENE_METHODS)
    for i, n in enumerate(names):
        e = [db[s]["res"][n]["work"]["sdf"] if db[s]["res"][n]["work"] else np.nan for s in seeds]
        axs[0].semilogy(np.full(len(e), i) + np.random.default_rng(i).uniform(-.15, .15, len(e)), e, "o", ms=4, alpha=.6)
        t = [db[s]["res"][n]["turn"] for s in seeds]
        axs[1].plot(np.full(len(t), i) + np.random.default_rng(i).uniform(-.15, .15, len(t)), t, "o", ms=4, alpha=.6)
    for a, yl in zip(axs, ("SDF queries to reach target (missing = not reached)", "max turning angle over the run (deg)")):
        a.set_xticks(range(len(names))); a.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
        a.set_ylabel(yl); a.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_scenes.png"), dpi=80)


# --------------------------------------------------------------------------- E5 memory sweep
def e5():
    prob = TrajectoryProblem(); fstar = reference_fstar(prob)
    out = {}
    print("m  | plain: iters evals | proposed: iters evals")
    for m in (1, 2, 4, 8, 16, 32):
        row = {}
        for name, spec in (("plain", dict(kind="plain", m=m)), ("proposed", dict(kind="precond", m=m))):
            r = run(prob, spec, max_iter=400); row[name] = work_to_target(r, fstar)
        out[m] = row
        fmt = lambda w: f"{w['iters']:5d} {w['evals']:6d}" if w else "  >400      -"
        print(f"{m:2d} | {fmt(row['plain'])} | {fmt(row['proposed'])}")
    jdump(out, "e5.json")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, mk in (("plain", "o-"), ("proposed", "s-")):
        ax.semilogx(list(out), [out[m][name]["evals"] if out[m][name] else np.nan for m in out], mk, label=name)
    ax.set_xlabel("L-BFGS memory m"); ax.set_ylabel(f"f+g evals to relative gap {TOL}"); ax.legend(); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e5_memory.png"), dpi=80)


# --------------------------------------------------------------------------- E6 mesh refinement
def e6():
    ds60 = 10.0 / 59
    kappa, nu, ell_phys = 20.0 * ds60 ** 3, 20.0 / ds60, 9.46 * ds60
    out = {}
    print("N   | w_acc     w_obs | plain: iters evals | proposed: iters evals")
    for N in (30, 60, 120, 240):
        prob = TrajectoryProblem.from_continuum(N, kappa, nu)
        ds = 10.0 / (N - 1)
        rho = ridge_for_length(prob.w_acc, ell_phys / ds)
        fstar = reference_fstar_ridge(prob, rho)
        row = {}
        for name, spec in (("plain", dict(kind="plain", m=4)), ("proposed", dict(kind="precond", m=4, ridge=rho))):
            r = run(prob, spec, max_iter=(10000 if name == "plain" else 600)); row[name] = work_to_target(r, fstar)
        out[N] = dict(row=row, w_acc=prob.w_acc, w_obs=prob.w_obs, rho=rho)
        fmt = lambda w: f"{w['iters']:5d} {w['evals']:6d}" if w else "  >cap       -"
        print(f"{N:3d} | {prob.w_acc:9.3g} {prob.w_obs:6.3g} | {fmt(row['plain'])} | {fmt(row['proposed'])}")
    jdump(out, "e6.json")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, mk in (("plain", "o-"), ("proposed", "s-")):
        ax.semilogy(list(out), [out[N]["row"][name]["iters"] if out[N]["row"][name] else np.nan for N in out], mk, label=name)
    ax.set_xlabel("number of waypoints N"); ax.set_ylabel(f"iterations to relative gap {TOL}")
    ax.legend(); ax.grid(alpha=.3, which="both"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e6_refinement.png"), dpi=80)


def reference_fstar_ridge(prob, rho, max_iter=1500):
    r = run(prob, dict(kind="precond", m=20, ridge=rho, max_step=0.5, gtol=1e-9), max_iter=max_iter)
    return float(r["f"].min())


# --------------------------------------------------------------------------- E7 spectra
def e7():
    prob = TrajectoryProblem()
    r = run(prob, dict(kind="precond", m=4, ridge=RHO, gtol=1e-8), max_iter=600)
    xs, x0 = r["iterates"][-1], prob.init_guess()
    Hs = prob.H_s.toarray(); n = Hs.shape[0]; res = {}
    for label, x in (("start x0", x0), ("solution x*", xs)):
        H = prob.hessian_fd(x)
        act = int(np.sum(prob.margin - prob._sdf(x.reshape(-1, 2)) > 0))
        eH = np.linalg.eigvalsh(H)
        rec = dict(active=act, eig_H_min=float(eH[0]), eig_H_max=float(eH[-1]), neg=int(np.sum(eH < -1e-9)),
                   cond_H=float(eH[-1] / eH[0]) if eH[0] > 0 else None, spectra={})
        for rho in (1e-12, 1e-2, 1.0):
            ev = np.sort(sl.eigh(H, Hs + rho * np.eye(n), eigvals_only=True))
            rec["spectra"][f"{rho:g}"] = dict(n_in_0p5_2=int(np.sum((ev >= 0.5) & (ev <= 2))), n_gt_2=int(np.sum(ev > 2)),
                                              n_lt_0p5=int(np.sum(ev < 0.5)), n_neg=int(np.sum(ev < 0)),
                                              min=float(ev[0]), median=float(np.median(ev)), max=float(ev[-1]),
                                              cond=float(ev[-1] / ev[0]) if ev[0] > 0 else None)
        res[label] = rec
        print(f"\n{label}: active waypoints {act}, eig(H) in [{eH[0]:.2e}, {eH[-1]:.2e}], negative eigenvalues: {rec['neg']}, "
              f"cond(H) = {rec['cond_H']}")
        print(f"   cond(H_s) = {np.linalg.cond(Hs):.2e}")
        for k, v in rec["spectra"].items():
            print(f"   rho={k:>6s}: eigs of M^-1 H in [0.5,2]: {v['n_in_0p5_2']:3d} | >2: {v['n_gt_2']:3d} | <0.5: {v['n_lt_0p5']:3d} | "
                  f"neg: {v['n_neg']:2d} | median {v['median']:.2f} max {v['max']:.3g}")
    jdump(res, "e7.json")
    H = prob.hessian_fd(xs)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.semilogy(np.sort(np.linalg.eigvalsh(H))[::-1], label="eig(H)")
    ax.semilogy(np.sort(np.linalg.eigvalsh(Hs))[::-1], label="eig(H_s)")
    for rho in (1e-12, RHO):
        ev = np.sort(sl.eigh(H, Hs + rho * np.eye(n), eigvals_only=True))[::-1]
        ax.semilogy(ev, label=f"eig(M^-1 H), rho={rho:g}")
    ax.set_xlabel("index"); ax.set_ylabel("eigenvalue"); ax.legend(fontsize=8); ax.grid(alpha=.3, which="both")
    ax.set_title("Spectra at the solution")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e7_spectra.png"), dpi=80)


# --------------------------------------------------------------------------- snapshots
def snap():
    prob = TrajectoryProblem()
    fig, axs = plt.subplots(2, 2, figsize=(13, 7))
    for col, step in enumerate((0.5, 0.1)):
        for row, (name, spec) in enumerate((("plain L-BFGS m=4", dict(kind="plain", m=4, max_step=step)),
                                            ("proposed m=4", dict(kind="precond", m=4, max_step=step)))):
            r = run(prob, spec, max_iter=250)
            ax = axs[row, col]
            for k in (1, 5, 10, 20, 40, 100, len(r["iterates"]) - 1):
                k = min(k, len(r["iterates"]) - 1); P = prob.full_path(r["iterates"][k])
                ax.plot(P[:, 0], P[:, 1], ".-", ms=2, lw=1, label=f"it {k}")
            for cx, cy, rr in prob.circles:
                ax.add_patch(plt.Circle((cx, cy), rr, fill=False))
                ax.add_patch(plt.Circle((cx, cy), rr + prob.margin, fill=False, ls="--", lw=.6))
            ax.set_xlim(0, 10); ax.set_ylim(-3.6, 2.2); ax.set_aspect("equal")
            fo, tu = path_metrics(prob, r["iterates"])
            ax.set_title(f"{name}, max_step={step}   (max turn {tu:.0f} deg, folds {fo})", fontsize=9)
            ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_snapshots.png"), dpi=80)


# --------------------------------------------------------------------------- zero-memory preconditioned gradient descent
def zero_memory():
    """m = 0: the preconditioned step -M^-1 g with a Wolfe line search (no L-BFGS memory)."""
    out = {}
    for w_obs in (20.0, 200.0):
        prob = TrajectoryProblem(w_obs=w_obs)
        f1 = jload("e1.json")[f"w_obs={w_obs:g}"]["fstar"]
        for rho in (1e-2, 1e-3):
            r = run(prob, dict(kind="precond", m=0, ridge=rho, scale=False), max_iter=4000)
            w = work_to_target(r, f1); fo, tu = path_metrics(prob, r["iterates"])
            out[f"w_obs={w_obs:g}|ridge={rho:g}"] = dict(work=w, turn=tu, folds=fo, final_gap=float(r["f"][-1] / f1 - 1))
            print(f"w_obs={w_obs:g} ridge={rho:g}: " + (f"iters {w['iters']} evals {w['evals']} SDF {w['sdf']}" if w else
                  f"not reached in 4000 iterations (final gap {r['f'][-1] / f1 - 1:.1e})") + f" | max turn {tu:.1f} folds {fo}")
    jdump(out, "zero_memory.json")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "scenes":
        scenes(int(sys.argv[2]), int(sys.argv[3]))
    else:
        globals()[cmd]()
