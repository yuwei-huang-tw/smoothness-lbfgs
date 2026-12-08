"""Green's function = inverse Fourier transform of the symbol of M; low-pass shape; spacing/units check."""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(_HERE)
sys.path[:0] = [ROOT, _HERE]
RESULTS = os.path.join(ROOT, 'results')
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from precond_lbfgs_traj import Config, TrajectoryProblem

cfg=Config(); p=TrajectoryProblem(cfg); n=p.n_free; w=cfg.w_acc
Hs=p.H_smooth.toarray(); k=n//2
theta=np.linspace(-np.pi,np.pi,400001)
sym=lambda rho: w*(2-2*np.cos(theta))**2+rho          # symbol of  w D2'D2 + rho I  (1 waypoint spacing)
print("rho     G(0): matrix | Fourier integral      G(5): matrix | Fourier integral")
for rho in (1e-2,1e-1,1.0):
    G=np.linalg.solve(Hs+rho*np.eye(n),np.eye(n)[:,k])
    I=lambda m: np.trapezoid(np.cos(m*theta)/sym(rho),theta)/(2*np.pi)
    print(f"{rho:5.0e}   {G[k]:.5f} | {I(0):.5f}          {G[k+5]:.5f} | {I(5):.5f}")

fig,axs=plt.subplots(1,2,figsize=(12,4.2))
th=np.logspace(-3,np.log10(np.pi),400)
for rho in (1e-3,1e-2,1e-1,1.0,10.0):
    g=1/(w*(2-2*np.cos(th))**2+rho); l,=axs[0].loglog(th,g,label=f"rho={rho:g}  (corner {(rho/w)**.25:.2f})")
    axs[0].axvline((rho/w)**.25,color=l.get_color(),ls=":",lw=.8)
axs[0].loglog(th,1/(w*th**4),'k--',lw=.8,label="rho=0:  1/(w theta^4)")
axs[0].set_xlabel("wavenumber theta  (rad per waypoint)   [long wavelength <- | -> short]"); axs[0].set_ylabel("gain of M^-1  (displacement per unit force)")
axs[0].set_title("M^-1 as a filter: flat 1/rho below the corner, falls as theta^-4 above"); axs[0].legend(fontsize=7); axs[0].grid(alpha=.3,which="both")
x=np.arange(n)-k
for rho in (1e-2,1e-1,1.0,10.0):
    G=np.linalg.solve(Hs+rho*np.eye(n),np.eye(n)[:,k]); axs[1].plot(x,G/G[k],label=f"rho={rho:g}")
axs[1].set_xlim(-30,30); axs[1].set_xlabel("waypoint offset from the pushed waypoint"); axs[1].set_ylabel("response / peak response")
axs[1].set_title("Green's function: where a unit push at one waypoint moves the others"); axs[1].legend(fontsize=7); axs[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(RESULTS, 'fig_greens_function_filter.png'),dpi=75)
