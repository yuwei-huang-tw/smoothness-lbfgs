# Notes on Smoothness-Preconditioned L-BFGS

### The waving problem in trajectory optimization with SDF obstacles

*Study note. Every number in this note is produced by the code in this repository (`experiments/`, `studies/`); figures and raw results are in [`results/`](results/).*

---

## Abstract

Trajectory optimization with a smoothness penalty and a signed-distance-field (SDF) obstacle penalty often shows a **waving effect** with L-BFGS: after the string escapes an obstacle through a hard penalty it keeps a sharp angle, and the smoothness term removes that angle very slowly, leaving waves that persist for hundreds or thousands of iterations. These notes look at the effect and at one remedy: the exact, constant Hessian of the smoothness term, regularized by a ridge $\rho$ and scaled by the usual secant factor $\gamma$, used as the initial matrix of L-BFGS,

$$H_0 = \gamma (H_s + \rho I)^{-1}.$$

For a right-angle corner (a horizontal chain meeting a vertical chain) under an acceleration-squared penalty, plain L-BFGS ($m=4$) needs 2,709 iterations to reduce the cost a thousandfold while a wave of displacement travels along the chain; the preconditioned version needs 8 (386 against 1 with a jerk-squared penalty). After escaping an obstacle, plain L-BFGS needs 1,263 to more than 8,000 further iterations as the penalty hardens from 20 to 20,000, against 59 to 268 for the preconditioned version (one plateau just above the target).

The notes also record why the smoothness Hessian is a good initial matrix (the preconditioned Hessian is the identity plus a term whose rank is the number of active obstacle waypoints), what the ridge does (a beam on an elastic foundation with decay length $\ell=(4w/\rho)^{1/4}$ waypoints, which sets how local the bending is), and what $\gamma$ does (amplitude, not shape).

On a 2-D benchmark the preconditioned method needs 19× fewer iterations than plain L-BFGS and 9× fewer function-plus-gradient evaluations than the best of four L-BFGS baselines. On 60 random scenes it reaches a $10^{-3}$ relative cost gap in 98% of cases within 300 iterations (median 67) while no plain L-BFGS baseline does. Newton-type methods with Hessian-vector products need 34 to 40 times more SDF queries unless they use the same smoothness preconditioner; with it, a trust-region Newton-CG is comparable or better when well tuned (35 vs 50 thousand median SDF queries) but more sensitive to its own settings. Under mesh refinement the iteration count stays between 33 and 69 ($N=30$ to $240$) while plain L-BFGS grows from 176 to more than 10,000.

![Corner example: plain L-BFGS (left) against preconditioned L-BFGS (right)](results/fig_w3_corner.gif)

*Corner example of Section 2.1. Top: the path. Bottom: the $y$-component of the second difference along the path: a corner is a spike, a wave is an alternating tail. Plain L-BFGS spreads the alternating pattern outward for hundreds of iterations; the preconditioned run is smooth after one step.*

## Contents

1. [Introduction](#1-introduction)
2. [Problem setting](#2-problem-setting) — [2.1 The waving problem](#21-the-waving-problem)
3. [Background: L-BFGS and preconditioning](#3-background-l-bfgs-and-preconditioning)
4. [Preconditioned L-BFGS](#4-preconditioned-l-bfgs)
5. [Analysis](#5-analysis)
6. [Experiments](#6-experiments)
7. [Failure modes and limitations](#7-failure-modes-and-limitations)
8. [Related work](#8-related-work)
9. [Observations and reproducibility](#9-observations-and-reproducibility)
10. [References](#references)

---

## 1. Introduction

Short-memory L-BFGS on a trajectory with a smoothness penalty shows a waving effect. When an obstacle is handled through a hard penalty, the string is pushed out of the field within a few iterations and keeps a sharp angle at the margin. The smoothness term then has to remove that angle, but its gradient is local and its Hessian is very ill-conditioned (condition number about $N^4$ in the number of waypoints $N$), so the long-wavelength part of the error decays extremely slowly. L-BFGS with a memory of $m=4$ to $10$ cannot hold the stiff and the soft directions at once, and the string oscillates around its final shape; the waves die out only after hundreds or thousands of iterations. The same behaviour appears as zig-zagging across the obstacle valley and, in some runs, as small loops at the obstacle margin.

Preconditioning gradient methods with the Hessian of a quadratic part of the cost is an established technique: Sobolev gradients [10] are the general form, CHOMP [5, 6] preconditions gradient descent with the smoothness matrix of a trajectory, and L-BFGS accepts any positive definite initial matrix [1–3]. The notes record what happens when the smoothness Hessian, a ridge and the secant scaling are put into the initial matrix of L-BFGS; related work is listed in Section 8.

The obstacle term is often available only as values and gradients (a neural field or a voxel grid), and each SDF query can be the dominant cost, so the notes count function evaluations, gradient evaluations and SDF point queries. Section 2.1 describes the waving mechanism, Section 3 recalls L-BFGS and preconditioning, Section 4 states the preconditioned iteration, Section 5 collects the analysis (spectrum, ridge, scaling, mesh dependence), and Section 6 reports the experiments, including those that did not help.

## 2. Problem setting

A 2-D path has $N$ waypoints $p_0,\dots,p_{N-1}$; the endpoints are fixed and the $n=2(N-2)$ interior coordinates form the vector $x$. The cost is $f=f_s+f_o$ with

$$
f_s=\tfrac12 w_{\rm acc}\sum_i\lVert p_{i+1}-2p_i+p_{i-1}\rVert^2 + \tfrac12 w_{\rm vel}\sum_i\lVert p_{i+1}-p_i\rVert^2,
\qquad
f_o=\tfrac12 w_{\rm obs}\sum_i\max\big(0, \delta-\phi(p_i)\big)^2 ,
$$

where $\phi$ is the SDF and $\delta$ the margin. A jerk-squared variant replaces the second difference by the third difference.

$f_s$ is exactly quadratic with a constant, banded Hessian $H_s$. The obstacle term has gradient $-w_{\rm obs} \mathrm{pen} \nabla\phi$ and Hessian

$$
H_o=w_{\rm obs}\sum_{\rm active}\Big[\nabla\phi \nabla\phi^\top-(\delta-\phi) \nabla^2\phi\Big].
$$

It is nonzero only at active waypoints ($\phi<\delta$) and is not positive semi-definite, because the second part has negative tangential curvature. The full Hessian is $H=H_s+H_o$. For $N=60$ and $w_{\rm acc}=20$, $H_s$ has eigenvalues from $1.6\times10^{-4}$ to $3.2\times10^{2}$ (condition number $2.0\times10^{6}$); the smallest eigenvalue scales like $(\pi/N)^4$.

Three kinds of work are counted: function evaluations, gradient evaluations, and SDF point queries. The gradient of $\phi$ is taken by central differences (4 extra queries per waypoint), so the SDF is treated as a black box.

**Benchmark.** $N=60$, start $(0,0)$, goal $(10,0)$, circular obstacles $(5, 0.15, r=1.4)$ and $(7.8, -2.2, r=0.9)$, $\delta=0.5$, $w_{\rm acc}=20$, $w_{\rm obs}\in\{20,200\}$, straight-line initialization. Wolfe line search ($c_1=10^{-4}$, $c_2=0.9$, step $\le1$) and a cap of $0.5$ on the largest per-waypoint displacement. A run is called converged when its cost is within a relative gap of $10^{-3}$ of the best cost found by any run on that scene.

### 2.1 The waving problem

A hard obstacle penalty (large $w_{\rm obs}$) pushes the string out of the field within a few iterations and leaves a sharp angle at the margin. A sharp angle has energy at all wavenumbers: the short wavelengths relax fast, and what remains is a long-wavelength error that relaxes slowly. For a quadratic $f=\tfrac12 x^\top H_s x$ with modes of curvature $\lambda_k=w (k\pi/N)^4$, one gradient step of length $1/\lambda_{\max}$ multiplies mode $k$ by $1-\lambda_k/\lambda_{\max}$. With $N=60$ and $w=20$, $\lambda_{\max}=320$ and $\lambda_1=1.6\times10^{-4}$, so the longest mode loses a fraction $5\times10^{-7}$ of its amplitude per step and the fifth mode 625 times more. L-BFGS with $m=4$ accelerates this, but it has to rebuild the information about these modes from a few $(s,y)$ pairs, which mix directions and leave oscillating remainders: the waves. Counting inflection points of the path (sign changes of the second difference) gives a simple measure of waving. A relaxed path has 0 to 2; the waves have up to 19 (Section 6.7).

With a preconditioner $M$ the same unit step multiplies mode $k$ by $1-\lambda_k/(\lambda_k+\rho)=\rho/(\lambda_k+\rho)$. Modes with $\lambda_k\gg\rho$ vanish in one step, and only the modes with $\lambda_k<\rho$ (about $(N/\pi)(\rho/w)^{1/4}$ per coordinate, Section 5.2) are left to the memory.

**A minimal example.** Take a horizontal chain with spacing $s$ that meets a vertical chain with spacing $2s$ at a right angle,

$$\dots,\ (-3s,0),\ (-2s,0),\ (-s,0),\ (0,0),\ (0,2s),\ (0,4s),\ (0,6s),\ \dots$$

with both ends fixed and the acceleration-squared penalty $\tfrac12 w\sum_i\lVert p_{i+1}-2p_i+p_{i-1}\rVert^2$. The second difference vanishes everywhere except at the corner, where it equals $c=(-s, 2s)$. The gradient $w D_2^\top D_2 p$ is therefore nonzero only at the corner and its two neighbours, and the forces (minus the gradient) are

| point | force |
|---|---|
| left neighbour | $(+1, -2) w s$ |
| corner | $(-2, +4) w s$ |
| upper neighbour | $(+1, -2) w s$ |

The corner is pulled up and to the left, which pulls the horizontal chain upward, while its neighbours are pushed the opposite way, downward. The moved neighbours create second differences of opposite sign at their own neighbours, and each gradient evaluation can pass the alternating push-down / pull-up pattern on by only one stencil width (the rows of the Hessian are $(1,-4,6,-4,1)$). The result is a wave that runs away from the corner along both chains. A jerk-squared penalty spreads the same initial force over five points, $(-1,+4,-6,+4,-1)\times(+1,-2) ws$. Both force patterns were checked numerically on the 60-point path of Section 6.7.

**Relation to the chain fountain.** The force pattern has zero net force and zero net torque, as the internal forces of a stiff short rod do (the energy is invariant under rigid translations and rotations, so its gradient is force-free and torque-free; checked numerically for both penalties). This is the picture of the chain fountain, where the chain is treated as a sequence of short rigid rods: a pull on the end of the leading rod does not act through its centre, the rod rotates, and the reaction from the pile it rests on turns a horizontal pull into a vertical lift that then travels along the chain. In the discretized string the bending stiffness plays the role of the rod rigidity, a few neighbouring points act as one stiff piece, and the counter-force that moves the neighbours downward is the reaction. The analogy is qualitative: the string has no rods, and the wave comes from the fourth-order stencil.

## 3. Background: L-BFGS and preconditioning

**Secant equation.** For $s=x_+-x$ and $y=g_+-g$ we have $y\approx Hs$, so an inverse-Hessian model $B$ should satisfy $By=s$. With $\sigma=1/(y^\top s)$ and $V=I-\sigma y s^\top$, the BFGS inverse update is

$$B_+=V^\top B V+\sigma s s^\top .$$

Since $Vy=0$, $B_+y=\sigma s (s^\top y)=s$ for any $B$, and $B_+$ stays positive definite whenever $s^\top y>0$ (guaranteed by a Wolfe search [3]).

**Two-loop recursion.** L-BFGS [1, 2] keeps the last $m$ pairs and applies the update $m$ times to an initial matrix $H_0$:

```
q = g
for i = newest ... oldest:  α_i = σ_i s_iᵀ q ;  q ← q − α_i y_i
r = H0 q
for i = oldest ... newest:  β = σ_i y_iᵀ r ;  r ← r + s_i (α_i − β)
d = −r
```

The standard choice is $H_0=\gamma I$ with $\gamma=s^\top y/y^\top y$, the least-squares fit of the secant equation $\gamma y\approx s$ (the scaling is discussed in [2]).

**Preconditioning.** The derivation never used $H_0=\gamma I$; any symmetric positive definite $H_0$ is allowed. Equivalently, substitute $z=M^{1/2}x$. Then $\tilde g=M^{-1/2}g$, $\tilde s=M^{1/2}s$, $\tilde y=M^{-1/2}y$, the Hessian becomes $M^{-1/2}HM^{-1/2}$, and plain L-BFGS in $z$ with $\tilde H_0=\tilde\gamma I$ is L-BFGS in $x$ with $H_0=\tilde\gamma M^{-1}$. The usual scaling in $z$, $\gamma=\tilde s^\top\tilde y/\tilde y^\top\tilde y$, reads

$$\gamma=\frac{s^\top y}{y^\top M^{-1}y},$$

which is the least-squares fit of the secant equation inside the family $\{\gamma M^{-1}\}$, measured in the $M$-norm.

## 4. Preconditioned L-BFGS

```
Factor M = H_s + ρI once (banded sparse LU)
while not converged:
  d = −twoLoop(g, H0 = γ_k M⁻¹),  γ_k = sᵀy / yᵀM⁻¹y of the newest pair (γ = 1 before the first pair)
  if max_i ‖d_i‖ > Δ:  d ← d · Δ / max_i ‖d_i‖           # step cap, Δ = 0.5
  α ≤ 1 from a strong-Wolfe line search
  store (s, y) if sᵀy > 0; keep the m newest pairs
```

The cost per iteration is the usual $O(mn)$ of L-BFGS plus one or two banded solves (the second for $y^\top M^{-1}y$). Settings used in the experiments (from the ablations in Section 6.3): $\gamma$-scaling on, Powell damping [3] off (strong Wolfe already gives $s^\top y>0$), no obstacle term in $M$, $m=4$, and a ridge chosen from a desired decay length $\ell$ in waypoints,

$$\rho=\frac{4 w_{\rm acc}}{\ell^{4}}\qquad(\ell\approx10\text{ waypoints gives }\rho=10^{-2}\text{ at }w_{\rm acc}=20).$$

Reference implementation: [`smooth_lbfgs.py`](smooth_lbfgs.py).

## 5. Analysis

### 5.1 Why $H_s$ is a good preconditioner: identity plus low rank

With $M=H_s$, $M^{-1}H=I+M^{-1}H_o$, and $H_o$ is supported on the active waypoints. All but a few eigenvalues of the preconditioned Hessian therefore equal 1, and a history with about as many pairs as there are outliers suffices. Measured on the benchmark (dense Hessian by finite differences of the analytic gradient):

| point | active waypoints | eigenvalues of $H$ | negative | $M^{-1}H$ ($\rho\to0$): in $[0.5,2]$ / above 2 / below 0.5 |
|---|---|---|---|---|
| start $x_0$ | 22 | $-160\dots333$ | 9 | 97 / 8 / 11 |
| solution $x^{\ast}$ | 3 | $4.0\times10^{-4}\dots322$ | 0 | 113 / 3 / 0 |

At the solution $\mathrm{cond}(H)=8.1\times10^{5}$ and $\mathrm{cond}(H_s)=2.0\times10^{6}$, while 113 of 116 eigenvalues of $M^{-1}H$ lie in $[0.5,2]$ (median 1.00) and exactly 3 outliers remain, one per active waypoint. The preconditioner therefore turns a spectrum spread over six orders of magnitude, which plain L-BFGS would have to resolve with a few pairs, into a bulk at 1 plus a handful of outliers that a short memory can capture. The number of outliers follows the active set. At the start there are 22 active waypoints and 19 outliers of $M^{-1}H$ (more than $m=4$ pairs can represent, and $H$ is indefinite). Along the preconditioned run the active set shrinks within a few iterations (22, 18, 14, 8, 4 active waypoints at iterations 0, 1, 2, 4, 7, with 19, 14, 11, 6, 6 outliers) and is empty around iteration 10; afterwards 2 to 3 waypoints touch the margin and 3 to 4 outliers remain. The early iterations are where the memory is stretched; they are also few.

![Spectra at the solution](results/fig_e7_spectra.png)

*Spectra of $H$, $H_s$ and $M^{-1}H$ at the solution (`experiments/paper_experiments.py e7`).*

### 5.2 The ridge: response function, low-pass filter, proximal weight

**Response function.** $M$ is a linear operator, and the Newton-like step solves $M\delta=f$, so $\delta=M^{-1}f$. Column $k$ of $M^{-1}$ is the displacement of every waypoint when a unit force acts on waypoint $k$ alone: the Green's (response) function $G$. Away from the ends $M$ is translation-invariant, so $G$ depends on the offset $n=i-k$, and the preconditioned step is a convolution of the forces with it: $d_i=-\sum_k G(i-k) g_k$. The width of $G$ is the locality of the method; plain gradient descent has width zero. Fourier analysis gives

$$G(n)=\frac1{2\pi}\int_{-\pi}^{\pi}\frac{e^{i\theta n}}{w (2-2\cos\theta)^2+\rho} d\theta .$$

In the continuum limit $w\theta^4+\rho$ has poles at $\pm\beta(1\pm i)$ with $\beta=(\rho/4w)^{1/4}$, so

$$G(n)=\frac{e^{-\beta|n|} \big(\cos\beta|n|+\sin\beta|n|\big)}{8 w \beta^{3}} .$$

This is the deflection of a beam on an elastic (Winkler) foundation [12]: bending stiffness $w$ and a spring of stiffness $\rho$ at every waypoint. The e-fold decay length is $\ell=1/\beta=(4w/\rho)^{1/4}$ waypoints, followed by a small opposite-sign lobe (the cosine). Numerical check against the matrix inverse at $\rho=0.1$: $G(0)=0.94838$ (matrix) vs $0.94835$ (integral); $G(5)=0.51120$ vs $0.51114$; at $\rho=1$ both give $0.17165$ and $0.02723$.

| $\rho$ | $10^{-4}$ | $10^{-3}$ | $10^{-2}$ | $10^{-1}$ | $1$ | $10$ |
|---|---|---|---|---|---|---|
| $\ell$ in waypoints ($w=20$) | 29.9 | 16.8 | 9.5 | 5.3 | 3.0 | 1.7 |

![Gain of M^-1 and Green's function](results/fig_greens_function_filter.png)

*Left: gain of $M^{-1}$ against wavenumber, flat at $1/\rho$ below the corner and falling as $\theta^{-4}$ above it. Right: the Green's function for four ridge values (`studies/check_filter_and_units.py`).*

**Low-pass filter.** In Fourier space $M^{-1}$ multiplies a force component of wavenumber $\theta$ by

$$\mathrm{gain}(\theta)=\frac{1}{w \theta^{4}+\rho}.$$

For $\theta^4\gg\rho/w$ the gain falls as $\theta^{-4}$ (jagged forces hardly move the string); for $\theta^4\ll\rho/w$ it is flat at $1/\rho$. Without the ridge the gain keeps rising as $\theta\to0$, up to $1/\lambda_{\min}=6.2\times10^{3}$ here, which is an extremely strong boost of whole-string motions. So the ridge does not remove low frequencies; it puts a ceiling $1/\rho$ on their amplification. The corner is at $\theta_c=(\rho/w)^{1/4}$, i.e. wavelength $2\pi (w/\rho)^{1/4}$ waypoints, and $\beta=\theta_c/\sqrt2$. The number of modes per coordinate with $\lambda_k<\rho$ (those whose gain is capped) is about $(N/\pi)(\rho/w)^{1/4}$: measured 1, 2, 5, 8, 16 for $\rho=10^{-3}\dots10$ against a prediction of 1.6, 2.8, 5.0, 8.9, 15.8.

**Proximal weight.** The ridge step minimizes

$$g^\top\delta+\tfrac12 \delta^\top H_s \delta+\tfrac{\rho}{2}\lVert\delta\rVert^2 ,$$

the last term penalizing leaving the current iterate (Levenberg–Marquardt damping [13], a proximal-point term [14]). Where the model has no curvature, $\delta=-g/\rho$, so $\rho$ is an inverse step length with units of curvature, the same as $w_{\rm obs}$.

**Units.** Positions have units of length $L$, so $w$ and $\rho$ both carry cost $/L^2$ and $\rho/w$ is dimensionless. The length $\ell$ above is therefore a count of waypoints along the string, not metres; the waypoint spacing $\Delta s$ is the missing conversion. A discrete beam with spacing $\Delta s$ has $\kappa=w \Delta s^{3}$ and a foundation stiffness $k=\rho/\Delta s$ per unit length, giving $\ell_{\rm phys}=\Delta s (4w/\rho)^{1/4}$. The peak of $G$ does not depend on $\Delta s$.

**Not a conditioning device.** The true Hessian has no $\rho$, so $M^{-1}H$ has eigenvalues $\lambda/(\lambda+\rho)$ on soft modes. At the solution the three obstacle outliers shrink from $8.5\times10^{3}$ ($\rho\to0$) to 251 ($\rho=10^{-2}$), 6.7 ($\rho=1$) and 1.4 ($\rho=10$), but a soft tail grows (3 eigenvalues below 0.5 at $\rho=10^{-2}$, 16 at $\rho=1$) and the overall condition number of $M^{-1}H$ stays between $6\times10^{3}$ and $3\times10^{4}$. The ridge trades large outliers for a soft tail and sets locality and a step ceiling.

### 5.3 The scaling $\gamma$: amplitude, not shape

The scaled preconditioner is

$$\gamma M^{-1}=\Big(\tfrac{w}{\gamma} D_2^\top D_2+\tfrac{\rho}{\gamma} I\Big)^{-1}:$$

both $w$ and $\rho$ are divided by $\gamma$, so the ratio $\rho/w$, and with it $\beta$ and the shape of $G$, are unchanged. $\gamma$ only multiplies the response. The division of labour is therefore: $\rho/w$ sets the shape (locality), and $\gamma$ sets the amplitude by fitting the secant equation along the most recent step. A consequence is that $\gamma M^{-1}$ is invariant to $M\to cM$, so with $\gamma$-scaling on (after the first iteration) only the dimensionless ratio $\rho/w$ matters.

$M$ contains no obstacle stiffness, but the observed curvature along the steps does. In an exploratory run on the benchmark ($\rho=10^{-3}$, cap 0.1) $\gamma$ dropped from 1 to $4\times10^{-5}$ within a few iterations and then fluctuated around a median of $2.6\times10^{-3}$: the landscape along the steps was about 400 times stiffer than the bare smoothness model. $\gamma$ can be read as recovering that missing stiffness as a scalar. This is consistent with the ablations (Section 6.3) but is an interpretation, not a proof.

![Effect of gamma scaling](results/fig_gamma_scale_effect.png)

*Left: $\gamma$ over the iterations. Middle and right: the string without and with $\gamma$-scaling (`studies/check_gamma_effect.py`).*

### 5.4 Why the iteration count should not grow with $N$

The identity-plus-low-rank structure (5.1) does not depend on $N$, while $\mathrm{cond}(H_s)$ grows like $N^4$, which is what plain L-BFGS suffers from. If the weights are scaled consistently with the discretization, $w_{\rm acc}=\kappa/\Delta s^{3}$ and $w_{\rm obs}=\nu \Delta s$, and the ridge from a fixed physical length, the number of active waypoints stays comparable across $N$ and the preconditioned problem should be roughly $N$-independent. Section 6.5 tests this.

## 6. Experiments

### 6.1 Main comparison

Work to reach a $10^{-3}$ relative cost gap ($m=4$ unless stated; $\rho=10^{-2}$; long baseline runs of up to 6,000 iterations for plain L-BFGS and 20,000 for SciPy L-BFGS-B so that the baselines can converge). For methods that use Hessian-vector products (Hv), evals = f + grad + 2 × Hv, since each product costs two obstacle-gradient evaluations (Section 6.6).

| method | $w_{\rm obs}=20$: iters / evals / SDF queries (×10³) | $w_{\rm obs}=200$: iters / evals / SDF queries (×10³) |
|---|---|---|
| plain L-BFGS m=4 | 1285 / 5206 / 901 | 1777 / 7201 / 1246 |
| plain L-BFGS m=20 | 1481 / 5967 / 1034 | 1464 / 5904 / 1024 |
| SciPy L-BFGS-B m=4 | 1247 / 2620 / 456 | 1420 / 2944 / 512 |
| SciPy L-BFGS-B m=20 | 1906 / 3918 / 682 | 1372 / 2832 / 493 |
| zero-memory preconditioned gradient descent (m=0, $\rho=10^{-2}$) [5, 6] | 1156 / 10297 / 1134 | not reached in 4000 iterations |
| Newton-CG (SciPy, Hv) | 27 / 4304 / 1238 | 57 / 10524 / 3024 |
| trust-ncg (SciPy, Hv) | 78 / 4751 / 1360 | not reached in 300 ($f/f^{\ast}=26.5$) |
| trust-region Newton-CG with smoothness $M$ (Hv) | 20 / 118 / 29 | 73 / 470 / 119 |
| **preconditioned L-BFGS m=4** | **66 / 279 / 47** | **147 / 678 / 109** |
| preconditioned L-BFGS m=20 | 51 / 216 / 37 | not reached in 600 (final gap $1.1\times10^{-3}$) |

Against the best plain L-BFGS baseline, preconditioned L-BFGS uses 9× fewer evaluations and 9.6× fewer SDF queries at $w_{\rm obs}=20$ (4.2× and 4.5× at $w_{\rm obs}=200$), and 19× fewer iterations than plain L-BFGS. A preconditioned iteration costs about the same as a plain one (0.75 to 0.82 ms vs 0.66 to 0.83 ms in this Python implementation). The zero-memory variant (the preconditioned gradient update of [5, 6], here with a Wolfe line search) is well-behaved (maximum turning angle 5 to 7°, no folds) but slow, so the smoothness metric supplies the good behaviour and the memory plus $\gamma$ supply the speed. Unpreconditioned Newton-type methods need 1.2 to 3.0 million SDF queries (25 to 60× as many) and fold the string (turning angle up to 178°). A trust-region Newton-CG that uses the same smoothness preconditioner is the strongest competitor: it needs fewer SDF queries at $w_{\rm obs}=20$ (29 vs 47 thousand) and a similar number at $w_{\rm obs}=200$ (119 vs 109 thousand), and its maximum turning angle is 2.9°. Section 6.6 compares the two on random scenes and across their settings.

![Convergence](results/fig_e1_convergence.png)

*Relative cost gap against iterations (left), SDF queries (middle) and gradient norm against iterations (right); rows: $w_{\rm obs}=20$ and $200$.*

### 6.2 Trajectory behaviour

The figure shows iterates for plain and preconditioned L-BFGS at caps 0.5 and 0.1. Plain L-BFGS drives the string into small loops at the margin of the obstacle; the preconditioned method bows smoothly. Two path metrics are taken over all iterates: the number of $x$-folds (segments with non-positive $x$-progress) and the maximum turning angle between consecutive segments.

![Snapshots](results/fig_snapshots.png)

### 6.3 Random scenes and ablations

60 random scenes (2 or 3 circles, radii 0.7 to 1.3, random positions, at least one penetrating the straight line, pairwise gaps of at least $2.4 \delta$ so the SDF crease is outside the active band), 300 iterations per run, convergence at a $10^{-3}$ relative gap to the best cost found on that scene. Medians over scenes:

| method | success | iterations | evals | SDF (×10³) | final $f/f^{\ast}$ | max turn | scenes with folds |
|---|---|---|---|---|---|---|---|
| plain m=4 | 0% | – | – | – | 1.54 | 120° | 60% |
| plain m=20 | 0% | – | – | – | 1.34 | 120° | 60% |
| SciPy L-BFGS-B m=4 | 0% | – | – | – | 1.69 | 132° | 62% |
| **preconditioned L-BFGS m=4** | **98%** | 67 | 310 | 49.7 | 1.000 | **4.2°** | **5%** |
| preconditioned, no $\gamma$-scaling | 95% | 46 | 288 | 39.2 | 1.000 | 14.4° | 17% |
| preconditioned + Powell damping | 98% | 66 | 324 | 50.9 | 1.000 | 4.2° | 5% |
| preconditioned + obstacle Gauss–Newton term in $M$ | 98% | 31 | 149 | 23.7 | 1.000 | 20.2° | 8% |
| plain m=4, cap 0.1 | 0% | – | – | – | 1.58 | 35.1° | 32% |
| preconditioned L-BFGS m=4, cap 0.1 | 98% | 69 | 371 | 55.5 | 1.000 | 5.3° | 0% |

The 0% rows are a budget statement, not a convergence failure: on the benchmark plain L-BFGS does converge, after about 1,300 to 1,800 iterations (Section 6.1). Three ablation results:

- **$\gamma$-scaling** costs speed (67 vs 46 iterations) but cuts the worst turning angle from 14.4° to 4.2° and the share of scenes with folds from 17% to 5%. The unscaled memory is what degrades behaviour: the zero-memory variant without scaling is well-behaved.
- **Powell damping** [3] made no measurable difference in these scenes. It was left off in the other experiments since strong Wolfe already gives $s^\top y>0$. A harmful effect was observed in some earlier exploratory runs and could not be reproduced here, so the evidence is only that it is not needed.
- **An obstacle Gauss–Newton term in $M$** is the fastest variant (31 iterations) but the least well-behaved (20.2°), consistent with its stiffness being tied to normals that rotate as the string moves (Section 7).

![Random scenes](results/fig_scenes.png)

*Per-scene SDF queries to reach the target (left; missing points did not reach it) and maximum turning angle (right), per method.*

### 6.4 Ridge sweep (benchmark, $m=4$)

| $\rho$ | $\ell$ (waypoints) | iterations, cap 0.5 / 0.1 | max turn, cap 0.5 / 0.1 | folds |
|---|---|---|---|---|
| $10^{-4}$ | 29.9 | 34 / 75 | 3.0° / 3.4° | 0 |
| $10^{-3}$ | 16.8 | 86 / 78 | 3.4° / 3.9° | 0 |
| $10^{-2}$ | 9.5 | 66 / 60 | 6.4° / 6.3° | 0 |
| $10^{-1}$ | 5.3 | 170 / 120 | 10.0° / 7.4° | 0 |
| $1$ | 3.0 | 158 / 180 | 35.3° / 17.2° | 0 |
| $10$ | 1.7 | 313 / 288 | 153° / 179° | 6 / 1 |

A larger ridge makes the string bend more locally (the turning angle grows), and beyond $\ell$ of about 5 waypoints the method becomes slower and the rolling returns. Small ridges are fast on this benchmark but leave a slow gradient tail ($\lVert g\rVert=1.6\times10^{-4}$ at $10^{-4}$ after the run). $\ell$ between 10 and 17 waypoints is used in the experiments.

![Ridge sweep](results/fig_e3_ridge.png)

### 6.5 Memory and mesh refinement

Memory (iterations / evals to the gap target; plain L-BFGS did not reach it within 400 iterations for any $m$):

| $m$ | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| preconditioned | 103 / 492 | 86 / 429 | 66 / 279 | 35 / 171 | 58 / 253 | 56 / 238 |

Even $m=1$ works, and the dependence on $m$ is not monotone. Refinement, with continuum-consistent weights ($w_{\rm acc}=\kappa/\Delta s^3$, $w_{\rm obs}=\nu\Delta s$, $\rho$ from a fixed physical length) and $m=4$:

| $N$ | 30 | 60 | 120 | 240 |
|---|---|---|---|---|
| plain L-BFGS, iterations / evals | 176 / 717 | 1285 / 5206 | 8034 / 32622 | not reached in 10,000 |
| preconditioned, iterations / evals | 33 / 173 | 69 / 327 | 57 / 272 | 54 / 248 |

Plain L-BFGS grows roughly sevenfold per doubling of $N$, while the preconditioned method stays flat, as 5.4 predicts. Four values of $N$ is a small evidence base.

<p>
<img src="results/fig_e5_memory.png" width="48%" alt="Memory sweep">
<img src="results/fig_e6_refinement.png" width="48%" alt="Mesh refinement">
</p>

### 6.6 Methods with Hessian-vector products

Hessian-vector products are the exact $H_s v$ plus a central difference of the black-box obstacle gradient (two obstacle-gradient evaluations, about 10 SDF queries per waypoint, counted in the SDF column). "TR Newton-PCG" is a Steihaug–Toint trust-region Newton-CG [15, 16] ([`baselines.py`](baselines.py)) with the same $M=H_s+\rho I$ as preconditioner and a trust region in the $M$-norm; its initial radius 0.1 and $\rho=10^{-4}$ were chosen on the benchmark and then fixed. Medians over the same 60 scenes:

| method | success | iterations | evals (f + g + 2Hv) | SDF queries (×10³) | max turn | scenes with folds |
|---|---|---|---|---|---|---|
| Newton-CG (SciPy) | 97% | 25 | 5888 | 1699 | 54.0° | 30% |
| trust-ncg (SciPy) | 98% | 60 | 6858 | 1968 | 31.5° | 30% |
| TR Newton-PCG, fixed setting | 98% | 24 | 139 | 35.0 | 2.0° | 0% |
| TR Newton-PCG, best of 6 settings per scene | 98% | 22 | 129 | 32.5 | 2.1° | 5% |
| preconditioned L-BFGS m=4 | 98% | 67 | 310 | 49.7 | 4.2° | 5% |

The smoothness preconditioner is the main ingredient. Without it, Newton-type methods need 34 to 40 times more SDF queries than preconditioned L-BFGS and fold the string in 30% of scenes. With it, the trust-region Newton-CG needs fewer iterations (24 vs 67), fewer evaluations (139 vs 310) and 1.4 times fewer SDF queries (35.0 vs 49.7 thousand), with smaller turning angles (2.0° vs 4.2°). Where Hessian-vector products are available and the settings are tuned, preconditioned Newton-CG is at least as good as preconditioned L-BFGS here.

Sensitivity to each method's own settings (same 60 scenes; "bad basin" = ended above 1.5× the best cost found on that scene):

| setting | success | median SDF queries (×10³) | bad-basin scenes |
|---|---|---|---|
| TR Newton-PCG, radius 0.1, $\rho=10^{-4}$ | 98.3% | 35.0 | 0 |
| TR Newton-PCG, radius 0.1, $\rho=10^{-2}$ | 96.7% | 61.6 | 0 |
| TR Newton-PCG, radius 1, $\rho=10^{-4}$ | 88.3% | 45.7 | 4 |
| TR Newton-PCG, radius 1, $\rho=10^{-2}$ | 96.7% | 75.9 | 0 |
| TR Newton-PCG, radius 10, $\rho=10^{-4}$ | 88.3% | 44.0 | 4 |
| TR Newton-PCG, radius 10, $\rho=10^{-2}$ | 88.3% | 79.2 | 4 |
| L-BFGS m=4, $\rho=10^{-4}$ | 98.3% | 27.8 | 0 |
| L-BFGS m=4, $\rho=10^{-2}$ | 98.3% | 49.7 | 0 |
| L-BFGS m=4, $\rho=1$ | 98.3% | 121.7 | 0 |

Larger initial trust radii let the Newton method jump into a different basin: 4 of 60 scenes end above 1.5× the best cost, and on the benchmark at $w_{\rm obs}=200$ three of six settings end at a different stationary point ($\lVert g\rVert$ below $10^{-7}$, cost 3.9× higher). L-BFGS with its step cap reached the target in 98.3% of scenes at every ridge tested ($10^{-4}$ to $1$). At $\rho=10^{-4}$ it needs a median of 27.8 thousand SDF queries, fewer than the best Newton setting, but its path behaviour was not measured on all scenes (maximum turn 3.0° on the benchmark).

Caveats: the Newton setting was tuned on the benchmark, the trust-region code is basic and has no step cap (which may remove the basin jumps), and finite-difference Hessian-vector products cost 10 SDF queries per waypoint, so an analytic or automatic-differentiation SDF Hessian would favour Newton further.

### 6.7 Waving after a sharp angle

**Corner example (chain-fountain-like).** The path of Section 2.1: a horizontal chain (30 points, spacing $s=10/59$) meeting a vertical chain (30 points, spacing $2s$) at the origin, $N=60$, both ends fixed, smoothness penalty only (A²: $w_{\rm acc}=20$, or J²: $w_{\rm jerk}=20$), no step cap, target $f/f_0\le10^{-3}$. The most negative point is the point of the horizontal chain with the lowest $y$ at that iteration; its index (the corner is point 29) shows where the downward part of the wave is.

| penalty | method | iterations | index of the most negative point at k = 10 / 50 / 150 |
|---|---|---|---|
| A² | plain L-BFGS m=4 | 2709 | 25 / 22 / 14 |
| A² | plain L-BFGS m=20 | 795 | 26 / 21 / 12 |
| A² | preconditioned m=4, $\rho=10^{-2}$ | 8 | – (converged) |
| J² | plain L-BFGS m=4 | 386 | 27 / 25 / 24 |
| J² | plain L-BFGS m=20 | 336 | 27 / 25 / 24 |
| J² | preconditioned m=4, $\rho=10^{-2}$ | 1 | – (converged) |

The plain runs show the wave: the most negative point moves away from the corner as the iterations proceed, and the downward excursion grows while it travels (left panels below). The preconditioned run also pushes the neighbours down at first (deepest excursion $-0.23$ for A² against $-0.34$ for plain $m=4$), but its profile is close to the final shape after three iterations and nothing travels. For J² the matrix $H_s$ is singular (any quadratic path with the fixed ends has zero cost), so a ridge $\rho>0$ is required; with $\rho=10^{-2}$ one step reaches the target, and the final J² path itself dips below the line, so only the A² excursions are transient. A V-shaped path (apex 1.8 below the line) under A² gives the same picture: 1,322 plain iterations for $m=4$ and 562 for $m=20$, against 8, 3 and 1 for $\rho=10^{-2}$, $10^{-4}$ and $10^{-8}$.

![Corner example, profiles over iterations](results/fig_w3_corner.png)

*Rows: A² and J². Columns: space-time map of $y$ along the horizontal chain (index against iteration) and profiles at iterations 0, 3, 10, 30, 100, first for plain L-BFGS (m=4), then for the preconditioned run.*

![V-shaped kink](results/fig_w1_kink.png)

*V-shaped kink under the smoothness penalty only: plain L-BFGS keeps the apex for 20 or more iterations while the preconditioned path flattens in a few steps.*

**Escaping an obstacle through a hard penalty.** Benchmark scene, cap 0.5, $m=4$. Escape is the first iteration at which the largest penetration of the margin is below 5% of the margin; extra inflection points are those beyond the inflection points of the final path, counted from the escape on.

| $w_{\rm obs}$ | method | iterations to escape | further iterations to a $10^{-3}$ gap | max extra inflections | iterations with extra inflections |
|---|---|---|---|---|---|
| 20 | plain | 22 | 1263 | 19 | 508 |
| 20 | preconditioned | 7 | 59 | 1 | 9 |
| 200 | plain | 11 | 1766 | 15 | 517 |
| 200 | preconditioned | 7 | 140 | 1 | 30 |
| 2000 | plain | 4 | 3214 | 17 | 1139 |
| 2000 | preconditioned | 7 | plateau at $1.1\times10^{-3}$ (137 with $\rho=10^{-3}$) | 1 | 19 |
| 20000 | plain | 4 | not reached in 8000 | 19 | 2962 |
| 20000 | preconditioned | 7 | 268 | 1 | 95 |

The harder the penalty, the faster the escape and the longer plain L-BFGS waves afterwards: 1263 to more than 8000 further iterations, with up to 19 extra inflection points persisting for up to 2962 iterations. The preconditioned run leaves at most one extra inflection point. At $w_{\rm obs}=2000$ and $\rho=10^{-2}$ it stalls at a $1.1\times10^{-3}$ gap ($\lVert g\rVert$ about $10^{-4}$), just above the target; $\rho=10^{-3}$ reaches it.

![Escape from the obstacle](results/fig_w2_escape.png)

*Relative cost gap against iteration for four penalty levels (dotted: escape).*

## 7. Failure modes and limitations

- **Obstacle term in $M$.** Preliminary diagnostics on the exploratory code: with a Gauss–Newton obstacle block in $M$, the uncapped step jumped from 2.2 at iteration 0 to 150 to 330 within a few iterations at cap 0.1. The block is stiff only along the normal at the starting point; the line passes nearly through the circle centre, so the side waypoints have nearly horizontal normals, and when the string moves down the normals rotate and the force acquires components along directions in which $M$ is soft (gain up to $1/\lambda_{\min}$). Rescaling the whole step by max-displacement then starves the waypoints that matter (the centre barely moves while the string sides saturate the cap). A Levenberg–Marquardt shift to enforce the cap did not help, because the oversized step came from the stored pairs, not from $H_0$ (`studies/diagnose_step_cap.py`).
- **Small step caps.** At a cap of 0.05 on the benchmark residual rolling was still seen for every ridge value tried (3 to 7 folds, 108° to 178°), and it also occurs without preconditioning. This was observed on one scene.
- **Homotopy flips.** The straight line passes almost through an obstacle centre, so a 0.15 offset decides whether the string goes above or below. Under tiny steps the string can flip over the top; seeding with a detour is advisable.
- **SDF creases.** If the active band overlaps a non-differentiable ridge of the SDF (the medial axis between obstacles) the gradient jumps and no line search progresses. The first test scene had this problem; the random scenes exclude it by construction.
- **Gradient tail.** With $\gamma$-scaling the cost converges first and $\lVert g\rVert$ decreases more slowly (about $10^{-5}$ after 300 iterations on the benchmark). Convergence criteria based on the cost gap may be preferable.
- **Jerk penalty.** $H_s$ is singular, so $\rho>0$ is required (Section 6.7).
- **Scope.** One problem family (2-D point trajectory, circular obstacles, acceleration or jerk smoothness), small $N$, wall-clock times from a Python implementation (SciPy L-BFGS-B is compiled), finite-difference Hessian-vector products and a basic trust-region code in the Newton baselines (Section 6.6), and no comparison with Gauss–Newton or SQP-style trajectory optimizers [8]. Results on high-dimensional robot arms are not covered.

![Step cap diagnostics](results/fig_diagnose_step_cap.png)

*Cap 0.05: uncapped step size (top), per-waypoint movement per iteration (middle) and string snapshots (bottom) for three variants.*

## 8. Related work

L-BFGS [1, 2] and its choices of initial matrix and scaling [2, 3] are standard; limited-memory quasi-Newton matrices are also used as preconditioners for conjugate gradients inside Newton methods [4]. Preconditioning gradient descent by the Hessian of a quadratic part of the cost is the Sobolev-gradient idea [10]; CHOMP [5, 6] applies it to trajectories with the smoothness matrix, and STOMP [7], TrajOpt [8] and Gaussian-process planners [9] use related smoothness structure. Truncated-Newton and trust-region conjugate-gradient methods [3, 15, 16] use Hessian-vector products instead of a quasi-Newton memory (Section 6.6). Structured quasi-Newton updates [11] keep the known Hessian part exactly and apply secant updates only to the remainder. The ridge is read in Section 5.2 as a beam on an elastic foundation [12] and as a Levenberg–Marquardt [13] / proximal [14] term.

## 9. Observations and reproducibility

The waving after a sharp angle is the slow relaxation of the long-wavelength modes of the smoothness term. Short-memory L-BFGS needs about 2,700 iterations to relax a right-angle corner (386 for a jerk-squared penalty) and keeps waving for 1,263 to more than 8,000 iterations after escaping a hard-penalty obstacle. Putting the smoothness Hessian, a ridge and the secant scaling into the initial matrix relaxes the corner in 1 to 8 iterations and removes the post-escape waving in 59 to 268 iterations (one plateau), with 9× fewer evaluations than the best plain L-BFGS on the benchmark and 34 to 40× fewer SDF queries than unpreconditioned Newton-type methods. The smoothness preconditioner is the main ingredient: a trust-region Newton-CG with the same preconditioner is as good or better where Hessian-vector products are available and its settings are tuned (35 vs 50 thousand SDF queries), while L-BFGS needs no Hessian-vector products and was less sensitive to its settings. The ridge sets locality and a step ceiling, $\gamma$ sets amplitude, and the memory only has to learn the few obstacle-induced outliers. Open points are the rolling at very small step caps, Gauss–Newton and SQP-style planners, and larger problems.

**Code and commands** (details in the [README](README.md)):

| what | command |
|---|---|
| main comparison, §6.1 | `python experiments/paper_experiments.py e1` |
| ridge sweep, §6.4 | `python experiments/paper_experiments.py e3` |
| random scenes, §6.3 | `python experiments/paper_experiments.py scenes 0 60` then `agg` |
| memory / refinement / spectra, §6.5, §5.1 | `python experiments/paper_experiments.py e5` / `e6` / `e7` |
| zero-memory preconditioned gradient descent, §6.1 | `python experiments/paper_experiments.py zero_memory` |
| Hessian-vector-product baselines, §6.6 | `python experiments/paper_newton_baseline.py e1` / `scenes 0 60` / `sens 0 60` / `grid200` |
| waving experiments, §6.7 | `python experiments/paper_waving.py w1` / `w2` / `w2_plateau` / `w3` / `w3gif` |
| Green's function, spectra, $\gamma$, step cap, §5, §7 | `python studies/check_*.py`, `python studies/diagnose_step_cap.py` |

## References

Entries marked **[v]** were checked against publisher, index or library pages. The others are classic references given from memory and should be checked before they are cited elsewhere.

- **[1] [v]** J. Nocedal, Updating quasi-Newton matrices with limited storage, *Mathematics of Computation* 35(151), 773–782, 1980.
- **[2] [v]** D. C. Liu and J. Nocedal, On the limited memory BFGS method for large scale optimization, *Mathematical Programming* 45(3), 503–528, 1989.
- **[3]** J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006.
- **[4] [v]** J. L. Morales and J. Nocedal, Automatic preconditioning by limited memory quasi-Newton updating, *SIAM Journal on Optimization* 10(4), 1079–1096, 2000.
- **[5] [v]** N. Ratliff, M. Zucker, J. A. Bagnell and S. Srinivasa, CHOMP: Gradient optimization techniques for efficient motion planning, *IEEE International Conference on Robotics and Automation (ICRA)*, 489–494, 2009.
- **[6] [v]** M. Zucker, N. Ratliff, A. D. Dragan, M. Pivtoraiko, M. Klingensmith, C. M. Dellin, J. A. Bagnell and S. S. Srinivasa, CHOMP: Covariant Hamiltonian optimization for motion planning, *International Journal of Robotics Research* 32(9–10), 1164–1193, 2013.
- **[7]** M. Kalakrishnan, S. Chitta, E. Theodorou, P. Pastor and S. Schaal, STOMP: Stochastic trajectory optimization for motion planning, *ICRA*, 2011.
- **[8] [v]** J. Schulman, Y. Duan, J. Ho, A. Lee, I. Awwal, H. Bradlow, J. Pan, S. Patil, K. Goldberg and P. Abbeel, Motion planning with sequential convex optimization and convex collision checking, *International Journal of Robotics Research* 33(9), 1251–1270, 2014.
- **[9] [v]** M. Mukadam, J. Dong, X. Yan, F. Dellaert and B. Boots, Continuous-time Gaussian process motion planning via probabilistic inference, *International Journal of Robotics Research* 37(11), 2018.
- **[10]** J. W. Neuberger, *Sobolev Gradients and Differential Equations*, Lecture Notes in Mathematics 1670, Springer, 1997.
- **[11]** J. E. Dennis, D. M. Gay and R. E. Welsch, An adaptive nonlinear least-squares algorithm, *ACM Transactions on Mathematical Software* 7(3), 348–368, 1981.
- **[12]** M. Hetényi, *Beams on Elastic Foundation*, University of Michigan Press, 1946.
- **[13]** K. Levenberg, A method for the solution of certain non-linear problems in least squares, *Quarterly of Applied Mathematics* 2, 164–168, 1944; D. W. Marquardt, An algorithm for least-squares estimation of nonlinear parameters, *Journal of the SIAM* 11(2), 431–441, 1963.
- **[14]** R. T. Rockafellar, Monotone operators and the proximal point algorithm, *SIAM Journal on Control and Optimization* 14(5), 877–898, 1976.
- **[15] [v]** T. Steihaug, The conjugate gradient method and trust regions in large scale optimization, *SIAM Journal on Numerical Analysis* 20(3), 626–637, 1983.
- **[16]** P. L. Toint, Towards an efficient sparsity exploiting Newton method for minimization, in *Sparse Matrices and Their Uses*, I. S. Duff (ed.), Academic Press, 57–88, 1981.
