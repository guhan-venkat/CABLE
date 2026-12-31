"""The comparison of versus.py on 48 volumes at a time.   OUT=file.json python last48.py SET NAME=KIND:PATH ...   (folder of versus.py in MODEL)
r per scan and signal on the last 48 volumes, on the first 48 scored ones, and as the mean over all separate windows of 48 volumes counted from the end; then signals, scans and people as always."""
import sys, os; sys.path[:0] = [os.environ["MODEL"]]
from versus import *
W = int(os.environ.get("WIN", 48)); set_ = sys.argv[1]; args = [a for a in sys.argv[2:] if "=" in a]
Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}; M = {a.split("=", 1)[0]: read(a.split("=", 1)[1], Y) for a in args}
ids = sorted(set.intersection(*[set(m) for m in M.values()])); U = sorted({person(n) for _, n in ids}); ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
print(set_, len(U), "people,", len(ids), "scans; windows of", W, "volumes"); R = {}
for name, cut in dict(whole=lambda n: [slice(None)], last=lambda n: [slice(n - W, n)], first=lambda n: [slice(0, W)], windows=lambda n: [slice(n - W * (i + 1), n - W * i) for i in range(n // W)]).items():
    print(name)
    for k, m in M.items():
        d = {}
        for s, n in ids: d.setdefault(person(n), {}).setdefault(n, []).append(np.mean([corr(m[s, n][c], Y[n][c]) for c in cut(len(Y[n]))], 0))
        R[name + "|" + k] = np.array([np.mean([np.mean(v, 0) for v in d[u].values()], 0).mean() for u in U])
    a = next(iter(M))
    for k in M: v = R[name + "|" + k]; q = R[name + "|" + a] - v; e = v - R["whole|" + k]; print(f"  {k:12s} r {v.mean():.4f} [{v.mean() - ci(v):.4f}, {v.mean() + ci(v):.4f}]" + (f"   {a} minus it {q.mean():+.4f} [{q.mean() - ci(q):+.4f}, {q.mean() + ci(q):+.4f}] {(q > 0).sum()}/{len(q)}" if k != a else "") + (f"   minus whole scan {e.mean():+.4f} [{e.mean() - ci(e):+.4f}, {e.mean() + ci(e):+.4f}]" if name != "whole" else ""))
json.dump(dict(set=set_, people=U, r={k: v.tolist() for k, v in R.items()}), open(os.environ["OUT"], "w"))
