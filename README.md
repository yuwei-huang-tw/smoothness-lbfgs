# Smoothness-preconditioned L-BFGS and the waving problem

L-BFGS with a smoothness penalty tends to leave **waves** in a trajectory: after the string escapes an obstacle through a hard SDF penalty it keeps a sharp angle, and the angle relaxes over hundreds or thousands of iterations. This repository holds a study note about that effect and about one remedy, using the exact smoothness Hessian (plus a ridge, scaled by the secant factor $\gamma$) as the initial matrix of L-BFGS:

$$H_0=\gamma\,(H_s+\rho I)^{-1}.$$

**Read the note: [NOTE.md](NOTE.md)** (derivations, analysis, experiments, failure modes).

![Corner example: plain L-BFGS (left) against preconditioned L-BFGS (right)](results/fig_w3_corner.gif)

## Headline numbers

| | plain L-BFGS (m=4) | preconditioned L-BFGS (m=4) |
|---|---|---|
| right-angle corner, A² penalty, iterations to $f/f_0\le10^{-3}$ | 2,709 | 8 |
| waving after escaping an obstacle ($w_{\rm obs}=20\dots20000$), further iterations | 1,263 to > 8,000 | 59 to 268 |
| 60 random scenes, reached a $10^{-3}$ gap within 300 iterations | 0% | 98% |
| benchmark, SDF queries to the target ($w_{\rm obs}=20$) | 901 k | 47 k |
| iterations for $N=30,60,120,240$ (continuum-scaled weights) | 176, 1285, 8034, > 10000 | 33, 69, 57, 54 |

Full tables, including a trust-region Newton-CG that uses the same preconditioner, are in the note.

## Quick start

```bash
pip install -r requirements.txt
python smooth_lbfgs.py            # plain vs preconditioned L-BFGS on the benchmark
```

```python
from smooth_lbfgs import TrajectoryProblem, Options, lbfgs

prob = TrajectoryProblem()                      # 2-D path, SDF obstacles, acceleration smoothness
pc   = prob.preconditioner(ridge=1e-2)          # M = H_s + ridge * I, factorized once
res  = lbfgs(prob.f, prob.grad, prob.init_guess(), precond=pc,
             opts=Options(history=4, max_step=0.5), extra=lambda: prob.n_sdf)
print(res.f, res.gn, len(res.iterates) - 1)
```

To use your own SDF pass `sdf=your_function` (any `(n, 2) -> (n,)` callable) to `TrajectoryProblem`; to use your own cost, give `lbfgs` any `fun`, `grad` and a `Preconditioner(H_s, ridge)` built from the constant Hessian of your quadratic part. The ridge can be chosen from a desired locality $\ell$ (in waypoints) with `ridge_for_length(w_acc, ell)`. A jerk-squared penalty is `TrajectoryProblem(w_acc=0, w_jerk=20)` (it needs `ridge > 0`).

## Layout

```
smooth_lbfgs.py        L-BFGS with pluggable H0, smoothness operators, 2-D SDF trajectory problem
baselines.py           Hessian-vector-product baselines (SciPy Newton-CG / trust-ncg, preconditioned trust-region Newton-CG)
experiments/           scripts that produce the tables and figures of the note
  paper_experiments.py   E1 comparison, ridge sweep, random scenes, memory, refinement, spectra, snapshots
  paper_newton_baseline.py   Hessian-vector-product baselines on the benchmark and the scenes, settings sensitivity
  paper_waving.py        waving experiments (V kink, escape from an obstacle, right-angle corner, animation)
studies/               exploratory studies behind Sections 5 and 7 (Green's function, spectra, gamma, step cap)
results/               figures (PNG/GIF) and raw results (JSON) used in the note
NOTE.md                the study note
```

Reproduce everything (a few minutes on a laptop; the 60-scene runs take most of it):

```bash
python experiments/paper_experiments.py e1
python experiments/paper_experiments.py e3
python experiments/paper_experiments.py scenes 0 60 && python experiments/paper_experiments.py agg
python experiments/paper_experiments.py e5
python experiments/paper_experiments.py e6        # plain L-BFGS runs up to 10,000 iterations
python experiments/paper_experiments.py e7
python experiments/paper_experiments.py snap
python experiments/paper_experiments.py zero_memory      # preconditioned gradient descent, m = 0
python experiments/paper_newton_baseline.py e1
python experiments/paper_newton_baseline.py scenes 0 60 && python experiments/paper_newton_baseline.py agg
python experiments/paper_newton_baseline.py sens 0 60 && python experiments/paper_newton_baseline.py sens_agg
python experiments/paper_newton_baseline.py grid200      # Newton settings that end in another basin
python experiments/paper_waving.py w1 && python experiments/paper_waving.py w2
python experiments/paper_waving.py w3 && python experiments/paper_waving.py w3gif
python experiments/paper_waving.py w2_plateau
```

Recommended settings: `Options(history=4, scale=True, damping=False, max_step=0.5)` and a ridge for $\ell\approx10$ waypoints.

## Notes on the numbers

All results come from one problem family (2-D point trajectory, circular obstacles, acceleration or jerk smoothness, $N=60$ unless stated) and a Python implementation; the limitations are listed in Section 7 of the note. Raw results are in `results/*.json`.
