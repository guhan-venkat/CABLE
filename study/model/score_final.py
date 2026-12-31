"""Scores of the final personal step (arm `fin` of fill.py), part J of the protocol.
    python score_final.py SET OUT.json with=DIR [without=DIR] [fmri=DIR] [other=DIR] [who=all|held|dev]
with, without: fill.py with EVID set, population with and without the heart; fmri: fmri_only.py; other: fill.py TASKS=first,other. SET may hold '~' for ':'.
Gap tasks: r inside each of the two passes, mean of 7 signals, scans averaged inside a person, then people (the statistic of P4). Tests: person as unit, two-sided sign flip, 95% t interval."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
import json; from score_fill import *
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)} p {flip(d):.5f}"
set_, out_, A = sys.argv[1].replace("~", ":"), sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:]); who = A.pop("who", "all"); runs = runs_of(set_, ["cf2"]); Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; tr_s = {r["run"]: r["tr"] for r in runs}
D = {n: load(d) for n, d in A.items()}; keep = lambda n: n in Y and (who == "all" or (person(n) in HELD) == (who == "held")); res = {}
def per(P, k):
    q = {}
    for n, v in P[k].items():
        if keep(n): q.setdefault(person(n), []).append(np.mean([one(p, Y[n], 0, k, tr_s[n]) for p in v], 0))
    return {u: np.mean(v, 0) for u, v in q.items()}
def cover(P, t, a, arm):
    k = (t, a, "cover_" + arm, "-"); q = {}
    for n, v in P.get(k, {}).items():
        if keep(n): q.setdefault(person(n), []).append(np.mean(v))
    return float(np.mean([np.mean(v) for v in q.values()])) if q else None
G = ("gap", "gapother", "sparse", "motion", "motionx")
for t, a in sorted({k[:2] for P in D.values() for k in P if k[0] in G}):
    M = {}
    for n in ("with", "without"):
        for arm, nm in (("fin", n), ("g0_0", n + ", population weights"), ("popn", n + ", population weights"), ("full", n + ", first version"), ("finsham", n + ", EEG of another scan")):
            for k in [k for k in D.get(n, {}) if k[:3] == (t, a, arm)]: M.setdefault(nm, per(D[n], k))
    for arm in ("joint", "plain", "line", "cubic", "lomb"):
        for k in [k for k in D.get("fmri", {}) if k[:3] == (t, a, arm)]: M[{"joint": "fMRI alone"}.get(arm, "fMRI alone, " + arm)] = per(D["fmri"], k)
    U = sorted(set.intersection(*[set(m) for m in M.values()])); v = {n: np.array([m[u] for u in U]) for n, m in M.items()}; res[f"{t}{a}"] = dict(people=U, r={n: x[:, 0].tolist() for n, x in v.items()}, inside={n: x[:, 2].tolist() for n, x in v.items()}, cover=cover(D.get("with", {}), t, a, "fin"), cover_without=cover(D.get("without", {}), t, a, "fin"))
    print(f"== {set_} {who} {t} {a}, {len(U)} people | r inside each pass (in brackets: mean of every hidden stretch removed)"); print("   " + " | ".join(f"{n} {x[:, 0].mean():.4f} ({x[:, 2].mean():.3f})" for n, x in v.items())); c = lambda p, q: print(f"   {p} minus {q}: {ci(v[p][:, 0] - v[q][:, 0])}") if p in v and q in v else None
    for p, q in (("with", "fMRI alone"), ("without", "fMRI alone"), ("with", "with, population weights"), ("without", "without, population weights"), ("with", "without"), ("with", "with, first version"), ("with, EEG of another scan", "fMRI alone")): c(p, q)
    print("   inside the stated 95% range:", res[f"{t}{a}"]["cover"], "| without the heart:", res[f"{t}{a}"]["cover_without"])
P = D.get("other", {})
for t, a in sorted({k[:2] for k in P if k[0] in ("first", "other", "rest")}):
    K = {k[2]: k for k in P if k[:2] == (t, a)}; pop = next(k for k in P if k[0] == "pop"); names = [n for n in P[K["fin"]] if keep(n)]; q = {}
    for arm, k in (("population", pop), *((x, K[x]) for x in ("fin", "full", "finsham", "own") if x in K)):
        for n in names:
            if n in P[k]: m = np.isfinite(P[K["fin"]][n][0][:, 0]); q.setdefault(arm, {}).setdefault(person(n), []).append(np.mean([corr(p[m], Y[n][m]).mean() for p in P[k][n]]))
    U = sorted(set.intersection(*[set(x) for x in q.values()])); v = {x: np.array([np.mean(y[u]) for u in U]) for x, y in q.items()}; res[f"{t}{a}"] = dict(people=U, r={x: y.tolist() for x, y in v.items()})
    print(f"== {set_} {who} known: {t} {a}, {len(U)} people | " + " | ".join(f"{x} {y.mean():.4f}" for x, y in v.items()))
    for x in ("fin", "full", "finsham"):
        if x in v: print(f"   {x} minus population: {ci(v[x] - v['population'])}")
json.dump(res, open(out_, "w"))
