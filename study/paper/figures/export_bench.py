"""The split released with UnEBOLT, 64 regions: r per region (mean over the six test scans) of CABLE and of our run of UnEBOLT -> OUT.json.   python export_bench.py OUT.json"""
import json, os, sys; os.environ["TARGETS"] = "65"; sys.path[:0] = [os.environ.get("MODEL", "/data/code/model14")]
from score_personal import *
Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of("C1a", ["cf2"])}; names = [x.strip() for x in open(EV / "y65/names.txt")]; g = np.load("/data/out/une_gate64.npz"); U = {k.split("|")[1]: g[k].astype(float) for k in g.files if k.startswith("test|") and k.endswith("|p")}
def read(d): z = np.load(f"/data/out/c/{d}/held5.npz"); return {k[4:]: z[k].astype(float) for k in z.files if k.startswith("ens|")}
A = dict(cable=read("held65_to"), cable_with_validation=read("held65_tv"), unebolt=U); ns = sorted(A["cable"]); r = {k: np.stack([corr(P[n][-len(Y[n]):][:, :64], Y[n][:, :64]) for n in ns]) for k, P in A.items()}
json.dump(dict(scans=ns, regions=names[:64], r={k: v.round(4).tolist() for k, v in r.items()}, published_unebolt=.418), open(sys.argv[1], "w")); print({k: round(float(v.mean()), 4) for k, v in r.items()}, "regions ahead", int((r["cable"].mean(0) > r["unebolt"].mean(0)).sum()))
