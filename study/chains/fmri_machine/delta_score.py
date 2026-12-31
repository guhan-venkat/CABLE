"""r inside the gaps for every personal freedom of the heart weights.  python delta_score.py SET DIR WITHOUT_HEART_DIR [dev]"""
import sys; sys.path[:0] = ["/data/code/model19"]
from score_fill import *
set_, d1, d0 = sys.argv[1:4]; who = sys.argv[4] if len(sys.argv) > 4 else "all"; runs = [r for r in runs_of(set_, ["cf2"]) if who == "all" or r["sub"] not in HELD]; Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; B, A = load(d1), load(d0)
def arm(P, k): q = {}; [q.setdefault(person(n), []).append(np.mean([one(p, Y[n], 0, k, 2.1)[0] for p in v])) for n, v in P[k].items() if n in Y]; return {u: float(np.mean(v)) for u, v in q.items()}
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}"
for a in (10, 20, 40):
    k0 = next((k for k in A if k[:3] == ("gap", a, "full")), None); base = arm(A, k0) if k0 else None
    for k in sorted([k for k in B if k[:2] == ("gap", a) and k[2] in ("full", "popn")], key=str):
        x = arm(B, k); us = sorted(x); d = np.array([x[u] - base[u] for u in us]) if base and set(us) <= set(base) else None; print(f"gap {a} {k[2]:5s} {k[3]:16s} {np.mean(list(x.values())):.4f}", "| minus no heart " + ci(d) if d is not None else "", len(us))
