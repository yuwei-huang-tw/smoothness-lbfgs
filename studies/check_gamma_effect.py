import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(_HERE)
sys.path[:0] = [ROOT, _HERE]
RESULTS = os.path.join(ROOT, 'results')
from precond_lbfgs_traj import *
from dataclasses import replace
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def metrics(p,r):
    folds=[];turn=[]
    for x in r['iters']:
        P=p.full_path(x); d=np.diff(P,axis=0)
        folds.append(int(np.sum(d[:,0]<=0)))
        a=np.arctan2(d[:,1],d[:,0]); da=np.abs(np.angle(np.exp(1j*np.diff(a)))); turn.append(da.max())
    return max(folds),np.degrees(max(turn))
base=Config(max_iter=250,max_step=0.1,ridge=1e-3)
variants={"old default (GN, damp, no scale)":dict(obs_in_M=True,use_powell_damping=True,scale_precond_h0=False),
 "no GN, no damp, no scale":dict(obs_in_M=False,use_powell_damping=False,scale_precond_h0=False),
 "YOUR: no GN, no damp, SCALE":dict(obs_in_M=False,use_powell_damping=False,scale_precond_h0=True),
 "no GN, DAMP, scale":dict(obs_in_M=False,use_powell_damping=True,scale_precond_h0=True),
 "GN, no damp, scale":dict(obs_in_M=True,use_powell_damping=False,scale_precond_h0=True)}
print("A) effect of each switch (max_step=0.1, ridge=1e-3)")
print(f"{'variant':36s} iters    f        |g|     max#folds  max turn(deg)  gamma min/median/max")
res={}
for n,kw in variants.items():
    cfg=replace(base,**kw); p=TrajectoryProblem(cfg); r=lbfgs(p,p.init_guess(),cfg,True); res[n]=(p,r)
    fo,tu=metrics(p,r); g=np.array(r['gammas'])
    gs=f"{g.min():.3g}/{np.median(g):.3g}/{g.max():.3g}" if kw['scale_precond_h0'] else "(not used)"
    print(f"{n:36s} {len(r['iters'])-1:4d}  {r['f'][-1]:.5f}  {r['gn'][-1]:.1e}   {fo:3d}       {tu:6.1f}       {gs}")
print("\nB) your configuration, ridge sweep")
for step in (0.1,0.05):
  for rho in (1e-3,1e-2,1e-1,1.0):
    cfg=replace(base,obs_in_M=False,use_powell_damping=False,scale_precond_h0=True,ridge=rho,max_step=step,max_iter=300)
    p=TrajectoryProblem(cfg); r=lbfgs(p,p.init_guess(),cfg,True); fo,tu=metrics(p,r); g=np.array(r['gammas'])
    print(f"step {step:4.2f} ridge {rho:6.0e}: iters {len(r['iters'])-1:3d} f={r['f'][-1]:.5f} |g|={r['gn'][-1]:.1e} folds {fo:2d} max turn {tu:5.1f} deg  gamma median {np.median(g):.3g} (rho*gamma median {rho*np.median(g):.3g})")
# gamma trace figure
fig,axs=plt.subplots(1,3,figsize=(17,4.3))
p,r=res["YOUR: no GN, no damp, SCALE"]
axs[0].semilogy(r['gammas']); axs[0].set_title("gamma = s'y / y'M^-1 y   (your settings, rho=1e-3)"); axs[0].set_xlabel("iteration"); axs[0].grid(alpha=.3,which="both")
for ax,name in zip(axs[1:],["no GN, no damp, no scale","YOUR: no GN, no damp, SCALE"]):
    p,r=res[name]
    for k in (5,15,30,60,len(r['iters'])-1):
        k=min(k,len(r['iters'])-1); P=p.full_path(r['iters'][k]); ax.plot(P[:,0],P[:,1],'.-',ms=2,lw=1,label=f"it {k}")
    for cx,cy,rr in p.cfg.obstacles: ax.add_patch(plt.Circle((cx,cy),rr,fill=False))
    ax.set_xlim(0,10); ax.set_ylim(-3.5,2); ax.set_aspect('equal'); ax.set_title(name); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(RESULTS, 'fig_gamma_scale_effect.png'),dpi=70)
