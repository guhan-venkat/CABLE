"""Part G3: gap filling with the heart against the same without it.   python gap_heart.py SET WITHOUT_DIR WITH_DIR [amount] [OUT.json]
r inside each of the two passes, as in score_fill.py (volumes of the hidden stretches, mean of 7 signals, scans averaged inside a person)."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
import json; from score_fill import *
set_, d0, d1 = sys.argv[1:4]; K = [int(sys.argv[4])] if len(sys.argv) > 4 else [10, 20, 40]; runs = runs_of(set_, ["cf2"]); Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; A, B = load(d0), load(d1); out = {}
def arm(P, a):
    k = next(k for k in P if k[:3] == ("gap", a, "full")); q = {}
    for n, v in P[k].items(): q.setdefault(person(n), []).append(np.mean([one(p, Y[n], 0, k, 2.1)[0] for p in v]))
    return {u: float(np.mean(v)) for u, v in q.items()}
for a in K:
    x, y = arm(A, a), arm(B, a); assert set(x) == set(y); d = np.array([y[u] - x[u] for u in sorted(x)]); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); out[a] = {u: [x[u], y[u]] for u in sorted(x)}
    print(f"{set_} gaps of {a} volumes, {len(d)} people: {np.mean(list(x.values())):.4f} -> {np.mean(list(y.values())):.4f}  {d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}")
if len(sys.argv) > 5: json.dump(out, open(sys.argv[5], "w"))
