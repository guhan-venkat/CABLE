import sys; sys.path[:0]=["/data/code/model22"]
from score_fill import *
set_,d1=sys.argv[1:3]; who=sys.argv[3] if len(sys.argv)>3 else "all"; runs=[r for r in runs_of(set_,["cf2"]) if who=="all" or r["sub"] not in HELD]; Y={r["run"]:r["Ynb"][FIRST:].astype(float) for r in runs}; B=load(d1); pop=B[next(k for k in B if k[0]=="pop")]
def ci(d): h=tdist.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}"
for a in sorted({k[1] for k in B if k[0]=="first"}):
    K={k[2]:k for k in B if k[:2]==("first",a)}; N=[n for n in B[K["cv"]] if n in Y]; f=lambda P: np.array([np.mean([corr(P[n][0][m],Y[n][m]).mean() for n in N if person(n)==u for m in [np.isfinite(B[K["cv"]][n][0][:,0])]]) for u in sorted({person(n) for n in N})]); b=f(pop)
    print(set_,"first",a,"min",len(b),"people | population",round(b.mean(),4)," | ".join(f"{q} {ci(f(B[K[q]])-b)}" for q in ("cv","ev1","full","g0.0001_0")), "| weights", np.round(np.mean([z[0] for z in B[K["weights"]].values()],0),2).tolist())
