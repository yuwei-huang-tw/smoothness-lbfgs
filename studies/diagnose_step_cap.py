"""
Diagnose what happens to the string when max_step is small.

For each configuration it shows
  (1) the size of the UNCAPPED step  max_i |d_i|  per iteration  (a huge value means M^-1 g is dominated by soft modes
      and the cap throws away almost all of it for the waypoints that matter),
  (2) a heat-map of how far each waypoint actually moved per iteration (rows: waypoint, columns: iteration),
  (3) the string at a few iterations.

Usage:  python studies/diagnose_step_cap.py --max_step 0.05 --iters 120
"""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(_HERE)
sys.path[:0] = [ROOT, _HERE]
import argparse
from dataclasses import replace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from precond_lbfgs_traj import Config, TrajectoryProblem, lbfgs

ap = argparse.ArgumentParser()
ap.add_argument("--max_step", type=float, default=0.05)
ap.add_argument("--iters", type=int, default=120)
ap.add_argument("--out", default=os.path.join(ROOT, "results", "fig_diagnose_step_cap.png"))
a = ap.parse_args()

base = Config(max_iter=a.iters, max_step=a.max_step)
variants = {
    "A: GN obstacle term, rescale cap": replace(base),
    "B: GN + 5% isotropic, rescale cap": replace(base, obs_iso_frac=0.05),
    "C: GN, Levenberg-Marquardt cap": replace(base, cap_mode="lm"),
}
fig, axs = plt.subplots(3, len(variants), figsize=(5.6 * len(variants), 11))
for j, (name, cfg) in enumerate(variants.items()):
    p = TrajectoryProblem(cfg)
    r = lbfgs(p, p.init_guess(), cfg, True)
    n = len(r["iters"]) - 1
    P0 = p.full_path(r["iters"][0])[1:-1]
    ic = int(np.argmin(np.linalg.norm(P0 - np.array(cfg.obstacles[0][:2]), axis=1)))
    raw = [np.linalg.norm(d.reshape(-1, 2), axis=1).max() for d in r["raw_dirs"]]
    mv = np.array([np.linalg.norm((r["iters"][k + 1] - r["iters"][k]).reshape(-1, 2), axis=1)
                   for k in range(n)]).T
    print(f"{name:36s} iters={n:4d} f={r['f'][-1]:.5g} |g|={r['gn'][-1]:.1e} "
          f"worst uncapped step={max(raw):.3g}  centre-wp mean move={mv[ic].mean():.4f} (cap {cfg.max_step})")

    ax = axs[0, j]
    ax.semilogy(raw, label="max |d| (uncapped)")
    ax.axhline(cfg.max_step, color="r", ls="--", label="max_step")
    ax.set_title(f"{name}\nf={r['f'][-1]:.4g}, |g|={r['gn'][-1]:.1e}", fontsize=10)
    ax.set_xlabel("iteration"); ax.legend(fontsize=7); ax.grid(alpha=.3, which="both")

    ax = axs[1, j]
    im = ax.imshow(mv, aspect="auto", origin="lower", vmin=0, vmax=cfg.max_step, cmap="viridis")
    ax.axhline(ic, color="w", lw=0.8, ls=":")
    ax.set_title("move per waypoint per iteration (dotted = waypoint nearest obstacle centre)", fontsize=8)
    ax.set_xlabel("iteration"); ax.set_ylabel("waypoint index")
    fig.colorbar(im, ax=ax)

    ax = axs[2, j]
    for k in sorted({0, n // 8, n // 4, n // 2, n}):
        Pk = p.full_path(r["iters"][k])
        ax.plot(Pk[:, 0], Pk[:, 1], ".-", ms=2, lw=1, label=f"it {k}")
    for cx, cy, rr in cfg.obstacles:
        ax.add_patch(plt.Circle((cx, cy), rr, fill=False))
    ax.set_xlim(0, 10); ax.set_ylim(-3.5, 2.5); ax.set_aspect("equal"); ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(a.out, dpi=70)
print("saved", a.out)
