import numpy as np, json, glob; from pathlib import Path
from scipy.stats import t as T
run=Path("/data/lodo/run"); corr=lambda a,b:(lambda a,b:(a*b).sum(0)/np.sqrt((a**2).sum(0)*(b**2).sum(0)+1e-12))(a-a.mean(0),b-b.mean(0))
def ci(d): h=T.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}"
def people(P,Y):
    o={}
    for n,p in P.items():
        if n in Y: L=len(Y[n]); o.setdefault(n.split("-scan")[0],[]).append(corr(np.asarray(p,float)[-L:],Y[n]).mean())
    return {k:np.mean(v) for k,v in o.items()}
print({str(k):v for k,v in json.load(open(run/"curve.json")).items()} if (run/"curve.json").stat().st_size<3000 else "curve file is long")
for d,own in (("nb",glob.glob("/data/out/swap/ab_C1a/base/*.npz")),("nat",glob.glob("/data/out/g/nat0/*.npz"))):
    Y={f.name[:-9]:np.load(f)["Y"].astype(float) for f in (run/"in/maps"/d).glob("*.meta.npz")}; Y={k:(v if len(v) else v) for k,v in Y.items()}
    G=lambda q:{k.split(":")[-1]:v for f in (run/f"pred/{q}/maps_est").glob("*.npz") for k,v in np.load(f).items() if k.startswith(d+":")}; A,L=G("cv8"),G("lodo"); B={}
    for f in own:
        z=np.load(f)
        for k in z.files:
            q=k.split("|")
            if len(q)==2 and q[0] in ("p","ens","nostate","m01") and (q[0] not in B or 1): B.setdefault(q[0],{})[q[1].split(":")[-1]]=z[k]
            elif len(q)==1 and "-scan" in k: B.setdefault("plain",{})[k.split(":")[-1]]=z[k]
    a,l=people(A,Y),people(L,Y); print(d,"pooled sets, m01, no alertness:",round(np.mean(list(a.values())),4),len(a),"| set left out:",round(np.mean(list(l.values())),4), "| own-set files", {k:len(v) for k,v in B.items()})
    for k,P in B.items():
        b=people(P,Y); u=sorted(set(a)&set(b)); print("   own set only,",k,round(np.mean([b[x] for x in u]),4),"pooled minus own",ci(np.array([a[x]-b[x] for x in u])))
