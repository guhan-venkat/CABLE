import sys, os; sys.path[:0]=["/data/code/model24"]
from cablea import *
import cablea, inspect
R=runs_of("C4",["cf2"]); r=R[0]; print(r["run"], {k:(v.shape if hasattr(v,"shape") else v) for k,v in r.items() if k!="Yraw"})
z=np.load("/data/out/c4/tv/c4_00.npz"); print([k for k in z.files if "|" not in k][:20], len(z.files)); ks=sorted({k.split("|")[0] for k in z.files}); print(ks)
for f in sorted(Path("/data/out/c4/tv").glob("c4_*.npz")):
    z=np.load(f); run=[k.split("|")[1] for k in z.files if k.startswith("ens|")][0]; a,b=z[f"ens|{run}"],z[f"nostate|{run}"]; print(f.name, run, "largest difference with and without alertness", float(np.abs(a-b).max()), "SD", float(a.std()))
print([n for n in dir(cablea) if "state" in n.lower() or "alert" in n.lower() or "post" in n.lower()])
