"""Part R: the start of a recording.  Accuracy of several models over the whole run, over its first minutes and after them.
    EVIDENCE=... FOLDS=... python part_r.py SET OUT.json base=KIND:DIR start=KIND:DIR [NAME=KIND:DIR ...]        kinds as in versus.py (cable, nostate, m01, net, fair, une); run from the model folder; ONLY=dev leaves the five NeuroBOLT people kept aside out
    python part_r.py pool FILE.json ...                                                                          R1 to R3 over the people of all files
whole: r over the volumes 12 to the end. first3: r over the volumes 12 to minute 3. after5: r over the volumes after minute 5, runs of at least 8 minutes. minutes: mean product of the standardised
signals (standardised over the whole run) inside a window, so that the windows add up to the whole-run r. Mean of 7 signals, scans averaged inside a person."""
import json, sys, os; import numpy as np
from scipy.stats import t as tdist
rng = np.random.default_rng(0); WIN = [(0, 1.5), (1.5, 3), (3, 5), (5, 10), (10, 25)]
def line(d, n=100000):
    d = np.asarray(d, float); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); s = np.concatenate([(rng.choice([-1., 1.], (5000, len(d))) * d).mean(1) for _ in range(n // 5000)])
    return f"{d.mean():+.4f} [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}] {int((d > 0).sum())}/{len(d)} p {(1 + (np.abs(s) >= abs(d.mean()) - 1e-12).sum()) / (n + 1):.5f}"
def tests(P, a="base"):
    names = list(P[0]); print("   whole run " + ", ".join(f"{k} {np.mean([p[k]['whole'] for p in P]):.4f}" for k in names))
    for k in names: print(f"   by minute {k:10s} " + " ".join(f"{np.nanmean([np.nan if p[k]['minutes'][i] is None else p[k]['minutes'][i] for p in P]):.3f}" for i in range(len(WIN))))
    for k in names:
        if k == a: continue
        for m in ("whole", "first3", "after5"):
            Q = [p for p in P if p[k][m] is not None and p[a][m] is not None]
            if len(Q) > 2: print(f"   {k} minus {a} {m:7s} {np.mean([p[a][m] for p in Q]):.4f} -> {np.mean([p[k][m] for p in Q]):.4f} " + line([p[k][m] - p[a][m] for p in Q]))
        for i in range(len(WIN)):
            Q = [p for p in P if p[k]["minutes"][i] is not None and p[a]["minutes"][i] is not None]
            if len(Q) > 2: print(f"   {k} minus {a} minutes {WIN[i]} " + line([p[k]["minutes"][i] - p[a]["minutes"][i] for p in Q]))
if __name__ == "__main__":
    if sys.argv[1] == "pool":
        A = []
        for f in sys.argv[2:]: x = json.load(open(f)); P = [{k: p[k] for k in ("base", "start")} for p in x["people"].values()]; print(f.split("/")[-1], len(P), "people"); tests(P); A += P
        print("ALL", len(A), "people"); tests(A); raise SystemExit
    sys.path[:0] = [os.getcwd()]
    from versus import *
    set_, out = sys.argv[1], sys.argv[2]; R = {r["run"]: r for r in runs_of(set_, ["cf2"])}; Y = {n: r["Ynb"][FIRST:].astype(float) for n, r in R.items()}; M = {a.split("=", 1)[0]: read(a.split("=", 1)[1], Y) for a in sys.argv[3:]}; ids = set.intersection(*[set(m) for m in M.values()]); S = {}
    for k, m in M.items(): print(k, len(m), "scans")
    assert all(len(m) == len(ids) for m in M.values())
    if os.environ.get("ONLY") == "dev": ids = {(q, n) for q, n in ids if R[n]["sub"].split(":")[-1] not in HELD}      # development: without the five people kept aside
    for s, n in sorted(ids):
        y, TR = Y[n], R[n]["tr"]; t = (np.arange(len(y)) + FIRST) * TR / 60; a, b = int((t < 3).sum()), int((t < 5).sum()); long = t[-1] >= 8
        for k, m in M.items():
            p = m[s, n]; c = (zs(p) * zs(y)).mean(1); w = [float(c[(t >= lo) & (t < hi)].mean()) if ((t >= lo) & (t < hi)).sum() > 8 else np.nan for lo, hi in WIN]
            S.setdefault(R[n]["sub"], {}).setdefault(k, []).append([corr(p, y).mean(), corr(p[:a], y[:a]).mean(), corr(p[b:], y[b:]).mean() if long else np.nan] + w)
    f = lambda x: None if not np.isfinite(x) else float(x); P = {}
    for u, d in S.items():
        P[u] = {}
        for k, v in d.items():
            with np.errstate(all="ignore"): v = np.array(v); q = [np.nanmean(v[:, j]) if np.isfinite(v[:, j]).any() else np.nan for j in range(v.shape[1])]
            P[u][k] = dict(whole=f(q[0]), first3=f(q[1]), after5=f(q[2]), minutes=[f(x) for x in q[3:]])
    json.dump(dict(set=set_, windows=WIN, people=P), open(out, "w")); print(set_, len(P), "people", len(ids), "scans"); tests(list(P.values()))
