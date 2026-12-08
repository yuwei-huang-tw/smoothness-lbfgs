import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(_HERE)
sys.path[:0] = [ROOT, _HERE]
RESULTS = os.path.join(ROOT, 'results')
from precond_lbfgs_traj import *
import scipy.linalg as sl
cfg=Config(); p=TrajectoryProblem(cfg); n=p.n_free; w=cfg.w_acc
Hs=p.H_smooth.toarray()
ev=np.linalg.eigvalsh(Hs)
print("== 1. beam-on-elastic-foundation Green's function: discrete M^-1 e_k vs closed form ==")
k=n//2
for rho in (1e-3,1e-2,1e-1,1.0,10.0):
    G=np.linalg.solve(Hs+rho*np.eye(n),np.eye(n)[:,k])
    b=(rho/(4*w))**0.25; x=np.arange(n)-k
    Gc=np.exp(-b*abs(x))*(np.cos(b*x)+np.sin(b*abs(x)))/(8*w*b**3)
    # compare near centre (boundary effects far away)
    sel=abs(x)<=max(3,int(3/b)) 
    err=np.max(abs(G[sel]-Gc[sel]))/abs(Gc[k])
    zero=np.where(np.diff(np.sign(G[k:]))!=0)[0]
    print(f"rho={rho:7.0e}  beta={b:.3f}/wp  e-fold length 1/beta={1/b:6.1f} wp  (w/rho)^(1/4)={(w/rho)**0.25:6.1f}  peak G={G[k]:.3e} vs 1/(8 w b^3)={1/(8*w*b**3):.3e}  rel err(near)={err:.1e}  first sign change at {zero[0] if len(zero) else None} wp (3pi/4b={3*np.pi/4/b:.1f})")
print("\n== 2. number of 'soft' modes (lambda_s < rho) per coordinate vs prediction (N/pi)(rho/w)^(1/4) ==")
for rho in (1e-3,1e-2,1e-1,1.0,10.0):
    print(f"rho={rho:7.0e}: count={np.sum(ev<rho):3d}   predicted={(n+1)/np.pi*(rho/w)**0.25:5.1f}   gain cap 1/rho={1/rho:8.1f}   (true max gain 1/lambda_min={1/ev[0]:.0f})")
