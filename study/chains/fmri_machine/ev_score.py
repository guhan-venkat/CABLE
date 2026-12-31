"""r inside the gaps for every setting of the personal step, and for the evidence-weighted averages.  python ev_score.py SET DIR [dev] [full table: 1]"""
import sys; sys.path[:0] = ["/data/code/model19"]
from score_fill import *
set_, d1 = sys.argv[1:3]; who = sys.argv[3] if len(sys.argv) > 3 else "all"; full = len(sys.argv) > 4; runs = [r for r in runs_of(set_, ["cf2"]) if who == "all" or r["sub"] not in HELD]; Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; B = load(d1)
def arm(k): q = {}; [q.setdefault(person(n), []).append(np.mean([one(p, Y[n], 0, k, 2.1)[0] for p in v])) for n, v in B[k].items() if n in Y]; return {u: float(np.mean(v)) for u, v in q.items()}
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}"
for a in (10, 20, 40):
    K = {k[2] + ("" if k[3] == "-" else ":" + k[3]): k for k in B if k[:2] == ("gap", a)}; x = {n: arm(k) for n, k in K.items() if not n.startswith("cover") and n.split(":")[0] not in ("weights", "line", "sham")}; us = sorted(x["popn"]); v = {n: np.array([q[u] for u in us]) for n, q in x.items()}
    g = {n: w.mean() for n, w in v.items() if n[0] == "g"}; best = max(g, key=g.get); print(f"== {set_} gap {a}: {len(us)} people | no EEG {v['plain'].mean():.4f} | population weights {v['popn'].mean():.4f} | fixed", {n: round(w.mean(), 4) for n, w in v.items() if n.startswith("full")}, "| best single setting", best, round(g[best], 4))
    for n in ("ev7", "ev1"): print(f"   {n} {v[n].mean():.4f} | minus population {ci(v[n]-v['popn'])} | minus fixed {ci(v[n]-v[[m for m in v if m.startswith('full')][0]])} | minus best single {ci(v[n]-v[best])}")
    for n in ("cover_ev7", "cover:0.3,0.002,0", "cover:0.3,0.002"):
        if n in K: print("   inside the 95% range", n, round(float(np.mean([np.mean(z) for m, z in B[K[n]].items() if m in Y])), 3), end="")
    print()
    if full and a == 20:
        A_ = sorted({float(n[1:].split("_")[0]) for n in g}); H_ = sorted({float(n.split("_")[1]) for n in g}); print("   rows: EEG weights, columns: heart weights", H_); [print("  ", f"{q:<7g}", " ".join(f"{g[f'g{q:g}_{b:g}']:.4f}" for b in H_)) for q in A_]
        W = np.mean([np.mean(z, 0) for m, z in B[K["weights"]].items() if m in Y], 0); print("   mean weight of every setting:", np.round(W, 3).reshape(len(A_), -1).tolist())
