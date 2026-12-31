"""Averages over parts of CABLE's twelve models, from their stored predictions: the eight with alignment, the four without, all twelve.
    python members.py SET FOLDER_OF_PREDICTIONS OUT.json          (environment as for ../model/cablea.py)"""
import sys, os, json, glob; sys.path[:0]=[os.environ.get("MODEL", "/data/code/model30")]
import numpy as np
from versus import *
from scipy.stats import t as T
set_, d, out = sys.argv[1:4]; runs={r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}
K={"all twelve":range(1,13),"eight aligned":range(1,9),"four not aligned":range(9,13),"m01":[1],"m01-m04, m09-m12":[1,2,3,4,9,10,11,12]}
O={k:{} for k in K}
for f in sorted(glob.glob(d+"/*.npz")):
    z=np.load(f)
    for q in [k[4:] for k in z.files if k.startswith("m01|")]:
        for k,m in K.items(): O[k].setdefault(q.split("-scan")[0].split("-run")[0],[]).append(np.mean(corr(np.mean([z[f"m{i:02d}|{q}"] for i in m],0).astype(float), runs[q])[:7]))
U=sorted(O["m01"]); V={k:np.array([np.mean(v[u]) for u in U]) for k,v in O.items()}
h=lambda x:T.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
print(set_,len(U),"people",{k:round(v.mean(),4) for k,v in V.items()})
for name,sel in (("all",[True]*len(U)),)+((("17 development",[u not in ("sub07","sub11","sub16","sub18","sub21") for u in U]),) if set_=="C1a" else ()):
    s=np.array(sel)
    for a,b in (("all twelve","eight aligned"),("all twelve","four not aligned"),("eight aligned","four not aligned")): x=(V[a]-V[b])[s]; print("  ",name,a,"minus",b,f"{x.mean():+.4f} [{x.mean()-h(x):+.4f}, {x.mean()+h(x):+.4f}] {(x>0).sum()}/{len(x)}")
json.dump(dict(set=set_, people=U, r={k: np.round(v, 5).tolist() for k, v in V.items()}), open(out, "w"))
