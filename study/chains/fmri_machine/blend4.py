"""Averages of CABLE and the networks (fixed weights, z-scored predictions per scan).  python blend4.py SET WHO NAME=KIND:PATH ...   the first model is CABLE"""
import sys; sys.path[:0] = ["/data/code/model18"]
from cablea import *
from scipy.stats import t as tdist
import versus
set_, who = sys.argv[1:3]; runs = [r for r in runs_of(set_, ["cf2"]) if who == "all" or (r["sub"] in HELD) == (who == "held")]; Y = {r["run"]: zs(r["Ynb"][FIRST:].astype(float)) for r in runs}; sub = {r["run"]: r["sub"].replace("sleep_", "") for r in runs}; U = sorted(set(sub.values())); M = {}
for a in sys.argv[3:]:
    n, kind = a.split("=", 1); q = {}
    for (s, k), p in versus.read(kind, Y).items(): q.setdefault(k, []).append(zs(np.asarray(p, float)))
    M[n] = {k: np.mean(q[k], 0) for k in Y} if all(k in q for k in Y) else print(n, "incomplete", len(q))
M = {k: v for k, v in M.items() if v}
def r(P): o = {}; [o.setdefault(sub[k], []).append(corr(P[k], Y[k]).mean()) for k in Y]; return np.array([np.mean(o[u]) for u in U])
def ci(v): h = tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return f"{v.mean():+.4f} [{v.mean()-h:+.4f}, {v.mean()+h:+.4f}] {int((v>0).sum())}/{len(v)}"
names = list(M); c0 = names[0]; c = r(M[c0]); print(set_, who, len(U), "people", c0, round(c.mean(), 4))
for n in names[1:]:
    for w in (.2, .35, .5): t = r({k: (1 - w) * M[c0][k] + w * M[n][k] for k in Y}); print(f"  {1-w:.2f} {c0} + {w:.2f} {n:9s} {t.mean():.4f}  {ci(t - c)}")
nets = [n for n in names[1:] if n != "heart"]
if len(nets) > 1:
    for w in (.35, .5): t = r({k: (1 - w) * M[c0][k] + w * np.mean([zs(M[n][k]) for n in nets], 0) for k in Y}); print(f"  {1-w:.2f} {c0} + {w:.2f} mean of {'+'.join(nets)} {t.mean():.4f}  {ci(t - c)}")
