# independent recount for the task-only arm: predictions from the weights H times the training fMRI (own code for the target filter), numpy and scipy only, nothing imported from scoring.py
import json, numpy as np
from scipy.signal import butter, filtfilt
FOUR=["Occipital pole","Inferior occipital gyrus","Calcarine cortex posterior","Descending occipital gyrus"]
b,a=butter(5,.15*2*2.1,btype="low")
def tgt(run):
    z=np.load(f"/data/nat/fmri/{run}.npz"); names=[str(c) for c in z["roi_names"]]; n=len(np.load(f"/data/nat/cache3/{run}.npz")["Ynb"]); y=filtfilt(b,a,z["roi"][:n,[names.index(q) for q in FOUR]].astype(float),axis=0)[12:]; return (y-y.mean(0))/y.std(0)
P={}; leak=0
for k in range(6):
    z=np.load(f"/data/outside/run/chk/H_f{k}.npz"); tr=[str(x) for x in z["train"]]; te=[str(x) for x in z["test"]]; leak+=len({x.split("-")[0] for x in tr}&{x.split("-")[0] for x in te}); assert all(x.endswith("-checker") for x in tr); Y=np.concatenate([tgt(r) for r in tr]); p=(z["H"].astype(float)@Y).reshape(len(te),86,4); P.update(dict(zip(te,p)))
print("training people that are also tested in a fold:",leak)
used=json.load(open("/data/code/outside/runs_used.json"))["runs"]; chk=[n for n in used if n.endswith("-checker")]; T={n:tgt(n)[:86] for n in chk}
def runs(rec,kind):
    person,scan=rec.split("-")[:2]; mine=[n for n in chk if n.startswith(person+"-")]; oth=[n for n in mine if n.split("-")[1]!=scan]
    if kind=="on" and f"{person}-{scan}-checker" not in mine: return []
    return oth if oth else ([] if kind=="on" else mine)
S={}
for kind in ("out","off","on"):
    for ver in ("",".n"):
        by={}
        for rec in P:
            if not rec.endswith("-"+kind+ver) : continue
            for n in runs(rec.replace(ver,"") if ver else rec,kind): by.setdefault(rec.split("-")[0],[]).append(((rec.split("-")[1],n),np.mean([np.corrcoef(P[rec][:,j],T[n][:,j])[0,1] for j in range(4)])))
        S[kind+ver]=by; x=np.array([np.mean([v for _,v in q]) for q in by.values()]); print((kind+ver).ljust(6),"people",len(x),"mean %.4f"%x.mean(),"sd %.3f"%x.std(ddof=1),"min %.3f"%x.min(),"above zero",int((x>0).sum()))
from scipy.stats import t
for a_,b_ in (("out","on"),("out","off"),("off","on"),("out.n","on.n")):
    d=[]
    for p in S[b_]:
        A,B=dict(S[a_].get(p,[])),dict(S[b_][p]); q=[A[k]-B[k] for k in A if k in B]
        if q: d.append(np.mean(q))
    d=np.array(d); h=t.ppf(.975,len(d)-1)*d.std(ddof=1)/len(d)**.5; h90=t.ppf(.95,len(d)-1)*d.std(ddof=1)/len(d)**.5; print(a_,"minus",b_,"n",len(d),"%.4f [%.4f, %.4f]"%(d.mean(),d.mean()-h,d.mean()+h),"90%% interval [%.4f, %.4f]"%(d.mean()-h90,d.mean()+h90))
