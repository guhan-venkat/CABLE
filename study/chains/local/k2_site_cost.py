import json, numpy as np
from scipy.stats import t as T
s=json.load(open("/data/lodo/run/score.json")); P=s["people"]; r=s["r"]; print(list(r)[:30] if isinstance(r,dict) else type(r))
ci=lambda d:(lambda h:f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}")(T.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
key=lambda a,b:next(k for k in r if a in k and b in k); rng=np.random.default_rng(0)
for m in ("maps_est","maps_mlp","fine_est"):
    A,L=np.array(r[key("cv8",m)]),np.array(r[key("lodo",m)]); D=np.array([p.split(":")[0] for p in P]); d=A-L; f=np.concatenate([(rng.choice([-1.,1.],(5000,len(d)))*d).mean(1) for _ in range(20)]); print(m,"known site",round(A.mean(),4),"new site",round(L.mean(),4),"cost",ci(d),"p",(1+(abs(f)>=abs(d.mean())-1e-12).sum())/(len(f)+1))
    for q in sorted(set(D)): print("   ",q,"with people of the site in training",round(A[D==q].mean(),4),"without",round(L[D==q].mean(),4),"cost",ci(d[D==q]))
