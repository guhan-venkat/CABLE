"""UnEBOLT's released split: three training runs of its code (seeds 12345, 2026, 114514) and their average, 64 regions, r per scan and region"""
import sys, os, json; os.environ["TARGETS"]="65"; sys.path[:0]=["/data/code/model14"]
from score_personal import *
Y={r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of("C1a",["cf2"])}; F={"12345":"/data/out/une_gate64.npz","2026":"/data/out/une_gate64_s2026.npz","114514":"/data/out/une_gate64_s114514.npz"}
def rd(f): g=np.load(f); return {k.split("|")[1]: g[k].astype(float) for k in g.files if k.startswith("test|") and k.endswith("|p")}
P={k:rd(f) for k,f in F.items()}; ns=sorted(P["12345"]); assert all(sorted(p)==ns for p in P.values())
def table(p,f=64): return np.stack([corr(p[n][-len(Y[n]):][:,:f],Y[n][:,:f]) for n in ns])
def cab(a): z=np.load("/data/out/c/held65_to/held5.npz"); return {k.split("|")[1]: z[k].astype(float) for k in z.files if k.startswith(a+"|")}
C=table(cab("ens")); T={k:table(p) for k,p in P.items()}; P["average"]={n: np.mean([(P[k][n]-P[k][n].mean(0))/P[k][n].std(0) for k in F],0) for n in ns}; T["average of predictions"]=table(P["average"])
print("CABLE", C.mean().round(4), C.mean(1).round(3)); [print(k, t.mean().round(4), t.mean(1).round(3), "CABLE ahead in", int((C.mean(1)>t.mean(1)).sum()), "of 6 scans,", int((C.mean(0)>t.mean(0)).sum()), "of 64 regions") for k,t in T.items()]
m=np.mean([T[k] for k in F],0); print("mean of the three runs", m.mean().round(4), "regions ahead", int((C.mean(0)>m.mean(0)).sum()))
json.dump({"scans":ns,"runs":{k:t.round(5).tolist() for k,t in T.items()}},open("/data/out/une_gate64_seeds.json","w")); print("mean over people", {k: round(float(np.mean([np.mean([t.mean(1)[i] for i,n in enumerate(ns) if n[:5]==p]) for p in sorted({n[:5] for n in ns})])),4) for k,t in {"CABLE":C,**T}.items()})
