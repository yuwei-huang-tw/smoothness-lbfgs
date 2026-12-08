"""
Hessian-vector-product baselines on the benchmark and on the 60 random scenes.

    python experiments/paper_newton_baseline.py e1
    python experiments/paper_newton_baseline.py scenes 0 15
    python experiments/paper_newton_baseline.py agg
"""
import os
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path[:0] = [ROOT, _HERE]
import json, os, sys
import numpy as np
from paper_experiments import (OUT, TOL, RHO, TrajectoryProblem, jdump, jload, path_metrics, random_scene, run,
                               work_to_target)
from baselines import run_scipy_newton, trust_newton_pcg

GRID = [(d0, rg) for d0 in (0.1, 1.0, 10.0) for rg in (1e-4, 1e-2)]      # (initial trust radius, ridge)
DEFAULT = (0.1, 1e-4)                                                    # picked on the benchmark, then fixed


def run_all(prob, fstar, max_iter):
    x0 = prob.init_guess()
    res = {"Newton-CG (scipy)": run_scipy_newton(prob, x0, "Newton-CG", 300),
           "trust-ncg (scipy)": run_scipy_newton(prob, x0, "trust-ncg", 300),
           "proposed L-BFGS m=4": run(prob, dict(kind="precond", m=4), max_iter=300)}
    tr = {g: trust_newton_pcg(prob, x0, prob.preconditioner(g[1]), max_iter=max_iter, delta0=g[0]) for g in GRID}
    res["TR Newton-PCG, fixed setting"] = tr[DEFAULT]
    ok = [(work_to_target(r, fstar), g) for g, r in tr.items()]
    ok = [(w, g) for w, g in ok if w]
    best = min(ok, key=lambda t: t[0]["sdf"])[1] if ok else DEFAULT
    res["TR Newton-PCG, best of 6 (oracle)"] = tr[best]
    return res


def summarize(prob, res, fstar):
    out = {}
    for n, r in res.items():
        fo, tu = path_metrics(prob, r["iterates"])
        out[n] = dict(work=work_to_target(r, fstar), final_ratio=float(r["f"][-1] / fstar), folds=fo, turn=tu,
                      total_iters=len(r["f"]) - 1)
    return out


def e1():
    allres = {}
    f1 = jload("e1.json")
    for w_obs in (20.0, 200.0):
        prob = TrajectoryProblem(w_obs=w_obs); fstar = f1[f"w_obs={w_obs:g}"]["fstar"]
        s = summarize(prob, run_all(prob, fstar, 1500), fstar); allres[f"w_obs={w_obs:g}"] = s
        print(f"\nw_obs={w_obs:g}")
        for n, v in s.items():
            w = v["work"]
            print(f"  {n:36s} " + (f"iters {w['iters']:4d} evals+2Hv {w['evals']:6d} SDF {w['sdf']:8d} time {w['ms']:7.1f} ms"
                                  if w else f"NOT reached ({v['total_iters']} its, f/f* = {v['final_ratio']:.2f})")
                  + f" | max turn {v['turn']:.1f} folds {v['folds']}")
    jdump(allres, "newton_e1.json")


def scenes(a, b):
    name = "newton_scenes.json"
    db = jload(name) if os.path.exists(os.path.join(OUT, name)) else {}
    base = jload("scenes.json")
    for seed in range(a, b):
        circles = random_scene(seed); prob = TrajectoryProblem(circles=circles); fstar = base[str(seed)]["fstar"]
        s = summarize(prob, run_all(prob, fstar, 600), fstar)
        db[str(seed)] = s; jdump(db, name); print("scene", seed, flush=True)


def agg():
    db = jload("newton_scenes.json"); seeds = sorted(db, key=int)
    names = list(db[seeds[0]])
    print(f"{len(seeds)} scenes; target relative gap <= {TOL}\n")
    print(f"{'method':36s} {'success':>8s} {'med iters':>9s} {'med evals+2Hv':>13s} {'med SDF':>9s} {'med f/f*':>9s} {'med turn':>9s} {'folds':>6s}")
    table = {}
    for n in names:
        recs = [db[s][n] for s in seeds]; ok = [r["work"] for r in recs if r["work"]]
        row = dict(success=len(ok) / len(recs), iters=float(np.median([w["iters"] for w in ok])) if ok else None,
                   evals=float(np.median([w["evals"] for w in ok])) if ok else None,
                   sdf=float(np.median([w["sdf"] for w in ok])) if ok else None,
                   ratio=float(np.median([r["final_ratio"] for r in recs])), turn=float(np.median([r["turn"] for r in recs])),
                   folds=sum(r["folds"] > 0 for r in recs) / len(recs))
        table[n] = row; f = lambda v, k: "-" if v is None else format(v, k)
        print(f"{n:36s} {row['success']*100:7.0f}% {f(row['iters'],'9.0f'):>9s} {f(row['evals'],'13.0f'):>13s} {f(row['sdf'],'9.0f'):>9s} "
              f"{row['ratio']:9.3f} {row['turn']:8.1f}° {row['folds']*100:5.0f}%")
    jdump(table, "newton_scenes_table.json")




# ---------------------------------------------------------------- sensitivity to the method's own settings
LB_SETTINGS = [1e-4, 1e-2, 1.0]          # L-BFGS ridge values


def sens(a, b):
    name = "sens_scenes.json"
    db = jload(name) if os.path.exists(os.path.join(OUT, name)) else {}
    base = jload("scenes.json")
    for seed in range(a, b):
        prob = TrajectoryProblem(circles=random_scene(seed)); fstar = base[str(seed)]["fstar"]; x0 = prob.init_guess()
        rec = {}
        for d0, rg in GRID:
            r = trust_newton_pcg(prob, x0, prob.preconditioner(rg), max_iter=600, delta0=d0)
            rec[f"TR-PCG d0={d0:g} ridge={rg:g}"] = dict(work=work_to_target(r, fstar), ratio=float(r["f"][-1] / fstar))
        for rg in LB_SETTINGS:
            r = run(prob, dict(kind="precond", m=4, ridge=rg), max_iter=300)
            rec[f"L-BFGS m=4 ridge={rg:g}"] = dict(work=work_to_target(r, fstar), ratio=float(r["f"][-1] / fstar))
        db[str(seed)] = rec; jdump(db, name); print("scene", seed, flush=True)


def sens_agg():
    db = jload("sens_scenes.json"); seeds = sorted(db, key=int); names = list(db[seeds[0]])
    print(f"{len(seeds)} scenes; per-setting success (relative gap <= {TOL}) and median SDF queries among successes\n")
    for n in names:
        recs = [db[s][n] for s in seeds]; ok = [r["work"] for r in recs if r["work"]]
        bad = sum(1 for r in recs if not r["work"] and r["ratio"] > 1.5)
        print(f"  {n:34s} success {100*len(ok)/len(recs):5.1f}%  median SDF {np.median([w['sdf'] for w in ok]) if ok else float('nan'):9.0f}"
              f"  (ended > 1.5x best cost: {bad} scenes)")


if __name__ == "__main__" and sys.argv[1] in ("sens", "sens_agg"):
    pass


def grid200():
    """Per-setting outcome of the preconditioned trust-region Newton-CG on the benchmark at w_obs = 200."""
    prob = TrajectoryProblem(w_obs=200.0); fstar = jload("e1.json")["w_obs=200"]["fstar"]; x0 = prob.init_guess()
    for d0, rg in GRID:
        r = trust_newton_pcg(prob, x0, prob.preconditioner(rg), max_iter=1500, delta0=d0)
        w = work_to_target(r, fstar)
        print(f"radius {d0:5.1f} ridge {rg:.0e}: " + (f"reached at iteration {w['iters']} (SDF {w['sdf']})" if w else
              f"NOT reached: final cost / best = {r['f'][-1] / fstar:.2f}, |g| = {r['gn'][-1]:.1e}"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("scenes", "sens"):
        globals()[cmd](int(sys.argv[2]), int(sys.argv[3]))
    else:
        globals()[cmd]()
