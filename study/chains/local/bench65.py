"""UnEBOLT's released split, 64 regions and the global signal: CABLE against our run of UnEBOLT. r per scan and region; people = 5, scans = 6"""
import sys, os; os.environ["TARGETS"]="65"; sys.path[:0]=["/data/code/model14"]
from score_personal import *
Y={r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of("C1a",["cf2"])}; person=lambda n: n.split("-scan")[0]
names=[x.strip() for x in open("/data/evidence/bridge009/y65/names.txt")]; print(len(names), names[:3], names[-1])
g=np.load("/data/out/une_gate64.npz"); print([ (k,g[k].shape) for k in g.files if k.startswith("test")][:3])
U={k.split("|")[1]: g[k].astype(float) for k in g.files if k.startswith("test|") and k.endswith("|p")}; V={k.split("|")[1]: g[k].astype(float) for k in g.files if k.startswith("test|") and k.endswith("|y")}
def rd(d,a): z=np.load(f"/data/out/c/{d}/held5.npz"); return {k.split("|")[1]: z[k].astype(float) for k in z.files if k.startswith(a+"|")}
A={"CABLE training people":rd("held65_to","ens"),"same without alertness":rd("held65_to","nostate"),"CABLE training + validation":rd("held65_tv","ens")}
ns=sorted(A["CABLE training people"]); print(ns, sorted(U))
def table(P,f=64): return np.stack([corr(P[n][-len(Y[n]):][:,:f],Y[n][:,:f]) for n in ns])
u=table(U); 
print("UnEBOLT 64 regions, mean over scans", u.mean().round(4), "per scan", u.mean(1).round(3))
if V: print("their target against ours: r", np.mean([corr(V[n][-len(Y[n]):][:,:64],Y[n][:,:64]).mean() for n in ns]).round(4))
for k,P in A.items():
    a=table(P); d=a.mean(1)-u.mean(1); print(f"{k:30s} 64 regions {a.mean():.4f}  per scan {a.mean(1).round(3)}  minus UnEBOLT {d.mean():+.4f} ({(d>0).sum()}/{len(d)} scans)  regions ahead {(a.mean(0)>u.mean(0)).sum()}/64   global signal {np.mean([corr(P[n][:,64:65],Y[n][:,64:65])[0] for n in ns]):.4f}")
