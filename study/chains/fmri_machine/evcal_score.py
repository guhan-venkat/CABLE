"""calibration with whole stretches known: fixed settings and the evidence-weighted average.  python evcal_score.py SET DIR [dev]"""
import sys; sys.path[:0] = ["/data/code/model19"]
from score_fill import *
set_, d1 = sys.argv[1:3]; who = sys.argv[3] if len(sys.argv) > 3 else "all"; runs = [r for r in runs_of(set_, ["cf2"]) if who == "all" or r["sub"] not in HELD]; Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; TR_ = {r["run"]: r["tr"] for r in runs}; B = load(d1); pop = B[next(k for k in B if k[0] == "pop")]
def per(f, names): q = {}; [q.setdefault(person(n), []).append(f(n)) for n in names]; return {u: float(np.mean(v)) for u, v in q.items()}
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}"
for t, a in sorted({k[:2] for k in B if k[0] in ("first", "other", "rest")}):
    K = {k[2] + ("" if k[3] == "-" else ":" + k[3]): k for k in B if k[:2] == (t, a)}; names = [n for n in B[K["ev7"]] if n in Y]
    def score(P):
        def f(n): p = P[n][0]; m = np.isfinite(B[K["ev7"]][n][0][:, 0]); return corr(p[m], Y[n][m]).mean()
        return per(f, names)
    b = score(pop); us = sorted(b); x = {n: score(B[k]) for n, k in K.items() if n.split(":")[0] not in ("cover", "weights")}; v = {n: np.array([q[u] for u in us]) for n, q in x.items()}; b = np.array([b[u] for u in us]); g = {n: w.mean() for n, w in v.items() if n[0] == "g"}; best = max(g, key=g.get); fx = [n for n in v if n.startswith("full")][0]
    print(f"== {set_} {t} {a}: {len(us)} people | population {b.mean():.4f} | fixed {fx} {v[fx].mean():.4f} ({ci(v[fx]-b)}) | best single {best} {g[best]:.4f} ({ci(v[best]-b)})")
    for n in ("ev7", "ev1"): print(f"   {n} {v[n].mean():.4f} | minus population {ci(v[n]-b)}")
    A_ = sorted({float(n[1:].split("_")[0]) for n in g}); H_ = sorted({float(n.split("_")[1]) for n in g}); print("   ", " | ".join(f"{q:g}: " + " ".join(f"{g[f'g{q:g}_{h:g}']:.4f}" for h in H_) for q in A_))
    if "weights" in K: W = np.mean([np.mean(z, 0) for m, z in B[K["weights"]].items() if m in Y], 0); print("    mean weights", np.round(W, 2).reshape(len(A_), -1).tolist())
