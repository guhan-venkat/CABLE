import sys, os; sys.path[:0] = ["/data/code/model18"]
import json; from score_fill import *
set_, d0, d1 = sys.argv[1:4]; who = sys.argv[4] if len(sys.argv) > 4 else "all"; runs = runs_of(set_, ["cf2"]); Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; A, B = load(d0), load(d1)
def ppl(f): q = {}; [q.setdefault(person(n), []).append(f(n)) for n in Y if n in f.__defaults__[0]]; return {u: np.mean(v) for u, v in q.items()}
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}"
def line(lab, fx, fy):
    x, y = ppl(fx), ppl(fy); us = sorted(set(x) & set(y)); d = np.array([y[u] - x[u] for u in us]); print(f"{lab:34s} {np.mean([x[u] for u in us]):.4f} -> {np.mean([y[u] for u in us]):.4f}  {ci(d)}")
kp = ("pop", 0, "full"); K = {k: v for k, v in A.items()}; kk = [k for k in A if k[0] == "pop"]
if kk: k = kk[0]; line("population, whole scan (offline)", lambda n, P=A[k]: corr(P[n][0], Y[n]).mean(), lambda n, P=B[k]: corr(P[n][0], Y[n]).mean())
sig = "cuneus heschl mfg precuneus putamen thalamus global".split()
for a in (10, 20, 40):
    for arm in ("full", "popn", "plain", "sham"):
        k = next((k for k in A if k[:3] == ("gap", a, arm)), None)
        if k and k in B: line(f"gap {a} {arm}", lambda n, P=A[k]: np.mean([one(p, Y[n], 0, k, 2.1)[0] for p in P[n]]), lambda n, P=B[k]: np.mean([one(p, Y[n], 0, k, 2.1)[0] for p in P[n]]))
