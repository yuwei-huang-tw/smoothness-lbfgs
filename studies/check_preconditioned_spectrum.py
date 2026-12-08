import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(_HERE)
sys.path[:0] = [ROOT, _HERE]
RESULTS = os.path.join(ROOT, 'results')
from precond_lbfgs_traj import *
from dataclasses import replace
import scipy.linalg as sl
base=Config(obs_in_M=False,use_powell_damping=False,scale_precond_h0=True,max_iter=400,max_step=0.5)
p=TrajectoryProblem(base); r=lbfgs(p,p.init_guess(),base,True); xs=r['iters'][-1]
print("solution found: iters",len(r['iters'])-1,"f",r['f'][-1],"|g|",r['gn'][-1])
# Hessian of full cost at x* by central differences of the (analytic) gradient
n=len(xs); H=np.zeros((n,n)); e=1e-6
for i in range(n):
    d=np.zeros(n); d[i]=e; H[:,i]=(p.grad(xs+d)-p.grad(xs-d))/(2*e)
H=0.5*(H+H.T)
Hs=p.H_smooth_full.toarray(); Ho=H-Hs
act=np.where(base.margin-p.sdf(xs.reshape(-1,2))>0)[0]
print("active waypoints at solution:",len(act)," | eig(H_obs): max %.1f, min %.1f"%(np.linalg.eigvalsh(Ho)[-1],np.linalg.eigvalsh(Ho)[0]))
print("eig(H): min %.2e max %.2e  cond %.1e   | eig(H_s): min %.2e max %.2e cond %.1e"%(np.linalg.eigvalsh(H)[0],np.linalg.eigvalsh(H)[-1],np.linalg.cond(H),np.linalg.eigvalsh(Hs)[0],np.linalg.eigvalsh(Hs)[-1],np.linalg.cond(Hs)))
print("\nspectrum of M^-1 H at the solution (M = H_s + rho I):")
print(" rho     | cond(M^-1 H) | #eig<0.1 | #eig in [0.1,2] | #eig>2 | min      median   max")
for rho in (0,1e-3,1e-2,1e-1,1,10):
    M=Hs+rho*np.eye(n) if rho>0 else Hs+1e-12*np.eye(n)
    ev=np.sort(sl.eigh(H,M,eigvals_only=True))
    print(f" {rho:6.0e} | {ev[-1]/ev[0]:11.2e}  | {np.sum(ev<0.1):4d}     | {np.sum((ev>=0.1)&(ev<=2)):4d}            | {np.sum(ev>2):4d}   | {ev[0]:.1e}  {np.median(ev):.2f}  {ev[-1]:.1f}")
