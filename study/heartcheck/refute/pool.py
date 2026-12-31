"""Pool the per-person numbers of the three sets (43 people) and write one JSON. Unit = person. 95% t intervals; two-sided sign flips, 100,000 draws."""
import sys, os, json; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from base import OUT, tint, show
from scipy.stats import t as Td, wilcoxon
C = {s: json.loads((OUT / f"cheap_{s}.json").read_text()) for s in ("held", "nat", "ucl")}; rng = np.random.default_rng(0); O = {}
def flip(v, n=100000): v = np.asarray(v); s = rng.choice([-1., 1.], (n, len(v))) @ v / len(v); return float((1 + (np.abs(s) >= abs(v.mean()) - 1e-12).sum()) / (n + 1))
P = lambda k, s=("held", "nat", "ucl"): [np.array(C[x][k]["people"]) for x in s if k in C[x]]
def row(k, save=None):
    a = P(k); v = np.concatenate(a); O[save or k] = dict(pooled=tint(v), sets=[round(float(x.mean()), 4) for x in a], n=[len(x) for x in a]); print(f"{k[:66]:66s} {show(v)} | " + " ".join(f"{x.mean():+.3f}" for x in a)); return v
print("== pooled over the people of the sets that have the number (five NeuroBOLT, NATVIEW, UCL)"); keys = [k for k in C["nat"] if isinstance(C["nat"][k], dict) and "people" in C["nat"][k]]
for k in keys:
    if k in C["ucl"] or k in C["held"]: row(k)
for k in C["held"]:
    if k not in keys and isinstance(C["held"][k], dict) and "people" in C["held"][k]: row(k)
g = P("gain, saved beats"); v = np.concatenate(g); n = [len(x) for x in g]; print("\n== the main number"); print("all", show(v), "p", flip(v), "| Wilcoxon p", wilcoxon(v).pvalue); S = O["main"] = dict(all=tint(v), p=flip(v))
for i, s in enumerate(("held", "nat", "ucl")): w = np.concatenate([x for j, x in enumerate(g) if j != i]); print(f"  {s} alone {show(g[i])} p {flip(g[i]):.5f} | without {s} {show(w)} p {flip(w):.5f}"); S[f"{s} alone"] = tint(g[i]) + [flip(g[i])]; S[f"without {s}"] = tint(w) + [flip(w)]
m = np.array([x.mean() for x in g]); se = np.sqrt(sum(x.var(ddof=1) / len(x) for x in g)) / 3; print("every set counted once: mean", round(float(m.mean()), 4), "interval over people within sets", np.round([m.mean() - 1.96 * se, m.mean() + 1.96 * se], 4), "| three sets as units", tint(m)); S["sets equal weight"] = [float(m.mean()), float(m.mean() - 1.96 * se), float(m.mean() + 1.96 * se)]; S["sets as units"] = tint(m)
o = np.sort(v); print("median", round(float(np.median(v)), 4), "| without the 5 largest", show(o[:-5]), "| 20% trimmed mean", round(float(o[9:-9].mean()), 4), "| smallest", np.round(o[:4], 4), "largest", np.round(o[-4:], 4)); S["median"] = float(np.median(v)); S["without 5 largest"] = tint(o[:-5]); S["largest"] = [float(x) for x in o[-4:]]
sg = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; M = np.stack([np.concatenate(P(f"signal {s}: gain")) for s in sg], 1); d = M[:, [4, 5, 6]].mean(1) - M[:, [0, 1]].mean(1); print("\nputamen, thalamus, global minus cuneus, Heschl:", show(d), "p", flip(d), "|", {s: round(float(M[:, i].mean()), 3) for i, s in enumerate(sg)}); O["deep and global minus sensory"] = tint(d) + [flip(d)]
print("\n== refits of member 1"); F = {s: json.loads(q.read_text()) for s in ("held", "nat", "ucl") for q in [next(iter(sorted(OUT.glob(f"refit_{s}_m01_base*.json"))), None)] if q}
own = {s: np.array(F[s]["own"]["people"]) for s in F}
for k in F["ucl"]:
    if not isinstance(F["ucl"][k], dict) or "people" not in F["ucl"][k] or k == "without": continue
    a = [np.array(F[s][k]["people"]) for s in F if k in F[s]]; b = [np.array(F[s][k]["gsr_people"]) for s in F if k in F[s]]; x, y = np.concatenate(a), np.concatenate(b); O["refit: " + k] = dict(gain=tint(x), sets=[round(float(q.mean()), 4) for q in a], regions_without_global=tint(y), p=flip(x, 20000)); print(f"{k:44s} {show(x)} | " + " ".join(f"{q.mean():+.4f}" for q in a) + f" | regions without global {show(y)}")
q = [np.mean([F[s][f"other person, fitted again ({j})"]["people"] for j in (1, 2, 3)], 0) for s in F]; print("other person, fitted again, mean of three draws:", show(np.concatenate(q)), "p", flip(np.concatenate(q))); O["refit: other person, mean of 3"] = tint(np.concatenate(q))
q = np.concatenate([own[s] - np.array(F[s]["rate only"]["people"]) for s in F]); print("spread on top of the rate:", show(q), "p", flip(q)); O["spread on top of rate"] = tint(q) + [flip(q)]
(OUT / "pooled.json").write_text(json.dumps(O, indent=1)); print("POOL_DONE")
