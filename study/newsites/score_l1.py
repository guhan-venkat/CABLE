"""Part L1: ds000116 as a sixth left-out set. Linear estimator and one-layer network on CABLE's maps trained on the other five sets; SIREN and SPaRCNet on the same maps when their files are given.
    python score_l1.py RUN6 OUT.json [siren=FILE.npz sparcnet=FILE.npz]"""
import sys, json; sys.path.insert(0, "/data/code/lodo")
from lodo import *; from scipy.stats import t as tdist
out, sets = Path(sys.argv[1]), "nb+rest+dg+ucl+nat+odd".split("+"); I = Inputs(out, "maps", sets); Y, sub = dict(zip(I.name, I.Y)), dict(zip(I.name, I.sub)); rng = np.random.default_rng(0); R = {}
def person(P):
    q = {}
    for n, p in P.items(): q.setdefault(sub[n], []).append(corr(np.asarray(p, float), Y[n]))
    return {u: np.mean(v, 0) for u, v in q.items()}
for k in ("est", "mlp"): z = np.load(out / f"pred/lodo/maps_{k}/odd.npz"); R[k] = person({n: z[n] for n in z.files})
for a in sys.argv[3:]:
    k, f = a.split("="); z = np.load(f); P = {}
    for q in z.files:
        n = [x for x in q.split("|") if ":" in x][-1].replace("c4:", "odd:"); P[n] = z[q][-len(Y[n]):]
    R[k] = person(P)
U = sorted(R["est"]); M = {k: np.array([v[u] for u in U]) for k, v in R.items()}; print(len(U), "people", {k: round(float(v.mean()), 4) for k, v in M.items()})
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); f = np.concatenate([(rng.choice([-1., 1.], (5000, len(d))) * d).mean(1) for _ in range(20)]); return dict(mean=float(d.mean()), low=float(d.mean() - h), high=float(d.mean() + h), up=int((d > 0).sum()), n=len(d), p=float((1 + (abs(f) >= abs(d.mean()) - 1e-12).sum()) / (len(f) + 1)))
T = {"level": ci(M["est"].mean(1))}
for k in M:
    if k != "est": T[f"linear - {k}"] = ci((M["est"] - M[k]).mean(1))
if "siren" in M and "sparcnet" in M: T["linear - mean of the two"] = ci((M["est"] - (M["siren"] + M["sparcnet"]) / 2).mean(1))
for k, v in T.items(): print(k, {a: round(b, 5) if isinstance(b, float) else b for a, b in v.items()})
json.dump(dict(people=U, r={k: v.round(5).tolist() for k, v in M.items()}, tests=T), open(sys.argv[2], "w"))
