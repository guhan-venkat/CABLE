# independent recount of the main score: predictions from f*.npz, truth from the target files of the two-day work (not from scoring.py), numpy only
import glob, json, itertools, numpy as np
P={}
for f in sorted(glob.glob("/data/outside/run/rest/f?.npz")):
    z=np.load(f)
    for k in z.files:
        if k.startswith("ens|"): P[k[4:]]=z[k]
used=json.load(open("/data/code/outside/runs_used.json"))["runs"]; chk=[n for n in used if n.endswith("-checker")]
def tgt(n): return np.load(f"/data/nat/cache3/{n}.npz")["Ynb"][12:98]
T={n:tgt(n) for n in chk}
def score(kind, ver=""):
    by={}
    for r in P:
        base,_,v=r.partition(".")
        if v!=ver or not base.endswith("-"+kind): continue
        person,scan=base.split("-")[:2]; mine=[n for n in chk if n.startswith(person+"-")]; other=[n for n in mine if n.split("-")[1]!=scan]
        if kind=="on" and f"{person}-{scan}-checker" not in mine: continue
        use=other if other else ([] if kind=="on" else mine)
        for n in use: by.setdefault(person,[]).append([np.corrcoef(P[r][:,j],T[n][:,j])[0,1] for j in range(7)])
    return {p:np.mean(v,0) for p,v in sorted(by.items())}
for kind in ("out","off","on"):
    s=score(kind); a=np.array(list(s.values())); x=a[:,0]; n=len(x); se=x.std(ddof=1)/n**.5
    rng=np.random.default_rng(5); fl=np.abs((rng.choice([-1,1],(200000,n))*x).mean(1))>=abs(x.mean())-1e-12
    print(kind,"people",n,"cuneus mean %.4f"%x.mean(),"t %.2f"%(x.mean()/se),"sign flip p %.4f"%fl.mean(),"median %.3f"%np.median(x),"sd %.3f"%x.std(ddof=1),"| mean of seven %.4f"%a.mean(), "| without nat09: %.4f"%np.mean([v[0] for p,v in s.items() if p!="nat09"]))
    if kind=="out":
        loo=[np.delete(x,i).mean() for i in range(n)]; print("  leaving one person out: %.3f to %.3f"%(min(loo),max(loo)))
        one=[p for p in s if p in ("nat01","nat02","nat03","nat09","nat10","nat18")]; print("  one-day people %.3f (n %d), two-day people %.3f (n %d)"%(np.mean([s[p][0] for p in one]),len(one),np.mean([s[p][0] for p in s if p not in one]),n-len(one)))
from scipy.stats import wilcoxon; x=np.array([v[0] for v in score("out").values()]); print("Wilcoxon p %.4f"%wilcoxon(x).pvalue)
