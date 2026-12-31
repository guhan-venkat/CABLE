"""Reviewer's checks on the saved predictions (ensemble) and targets. Own code.
 1 shift of the prediction against the target   2 slow trends, frequency bands, place in the run   3 richer nuisance regressors   4 duplicates of runs   5 other simple scores"""
import json, numpy as np, itertools, sys, glob, re
from scipy.stats import t as T
Z = np.load("/data/rev/ens_and_targets.npz"); U = json.load(open("/data/code2/jne/twoday/runs_used.json")); D = "/data/nat"
get = lambda a, r: Z[f"{a}|{r}"]; runs = [k.split("|")[1] for k in Z.files if k.startswith("day|")]; pers = lambda r: r.split("-scan")[0]; sess = lambda r: int(r.split("-scan")[1][0]); people = sorted(U["days"]); isday = lambda r, k: sess(r) == U["days"][pers(r)][k]
def pearson(a, b): a = a - a.mean(0); b = b - b.mean(0); return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-30)
def signflip(d): d = np.asarray(d); n = len(d); S = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2. - 1; return float((np.abs(S @ d) >= abs(d.sum()) - 1e-12).mean())
def summ(x): x = np.asarray(x); h = T.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return f"{x.mean():+.4f} [{x.mean() - h:+.4f}, {x.mean() + h:+.4f}] p {signflip(x):.5f} better {(x > 0).sum()}/{len(x)}"
def byperson(v, k): return np.array([np.mean([v[r] for r in runs if pers(r) == q and isday(r, k) and r in v]) for q in people if any(pers(r) == q and isday(r, k) and r in v for r in runs)])
def gain(f, k, a="day", b="pop"):                                    # f(prediction, target, run) -> r
    A, B = {r: f(get(a, r), get("target", r), r) for r in runs if isday(r, k)}, {r: f(get(b, r), get("target", r), r) for r in runs if isday(r, k)}; A = {r: v for r, v in A.items() if np.isfinite(v)}; B = {r: B[r] for r in A}; x, y = byperson(A, k), byperson(B, k); return x, y
part = sys.argv[1:] or ["1", "2", "3", "4", "5"]
if "1" in part:
    print("== 1. prediction moved against the target by k volumes (k > 0: prediction later than the target)")
    S = range(-6, 7); logs = {r: json.load(open(f"{D}/eeg/log/{r}.json"))["from_"] for r in runs}
    def rs(p, y, s): return pearson(p[max(0, -s):len(p) - max(0, s)], y[max(0, s):len(y) + min(0, s)]).mean() if False else pearson(p[:len(p) - s] if s >= 0 else p[-s:], y[s:] if s >= 0 else y[:len(y) + s]).mean()
    # rs(p, y, s): prediction at t against target at t + s
    for a in ("pop", "day", "same"):
        for k in (1, 0):
            m = [np.mean([np.mean([rs(get(a, r), get("target", r), s) for r in runs if pers(r) == q and isday(r, k)]) for q in people]) for s in S]; print(f"  {a:5s} day {k + 1}: r with the target s volumes later", dict(zip(S, np.round(m, 3).tolist())))
    best = {r: S[int(np.argmax([rs(get("pop", r), get("target", r), s) for s in S]))] for r in runs}; r0 = {r: rs(get("pop", r), get("target", r), 0) for r in runs}
    for g in ("triggers", "gradients"):
        L = [r for r in runs if logs[r] == g]; c = {s: sum(best[r] == s for r in L) for s in S}; print(f"  grid from {g}: {len(L)} runs, r at 0 mean {np.mean([r0[r] for r in L]):.3f}, best shift counts {c}")
    far = [(r, best[r], round(float(r0[r]), 2)) for r in runs if abs(best[r]) > 1]; print("  runs with best shift beyond one volume:", len(far), far)
    print("  gain without runs whose grid came from the gradients:", {k + 1: summ((lambda x, y: x - y)(*gain(lambda p, y, r: pearson(p, y).mean() if logs[r] == "triggers" else np.nan, k))) for k in (1, 0)})
if "2" in part:
    print("== 2. slow trends and bands")
    for name, deg in (("as scored", 0), ("straight line out", 1), ("cubic out", 3), ("6th order out", 6), ("10th order out", 10)):
        def f(p, y, r, deg=deg): t = np.linspace(-1, 1, len(y)); V = np.polynomial.legendre.legvander(t, deg); H = V @ np.linalg.pinv(V); return pearson(p - H @ p, y - H @ y).mean()
        for k in (1, 0): x, y = gain(f, k); print(f"  {name:18s} day {k + 1}: pop {y.mean():.3f} day {x.mean():.3f} gain {summ(x - y)}")
    fr = [(0, .01), (.01, .03), (.03, .06), (.06, .15)]
    for lo, hi in fr:
        def f(p, y, r, lo=lo, hi=hi): q = np.fft.rfftfreq(len(y), 2.1); m = (q > lo) & (q <= hi); A, B = np.fft.rfft(p, axis=0)[m], np.fft.rfft(y, axis=0)[m]; return ((A.conj() * B).real.sum(0) / np.sqrt((abs(A) ** 2).sum(0) * (abs(B) ** 2).sum(0))).mean()
        for k in (1, 0): x, y = gain(f, k); print(f"  band {lo}-{hi} Hz day {k + 1}: pop {y.mean():.3f} day {x.mean():.3f} gain {summ(x - y)}")
    share = np.mean([[(np.abs(np.fft.rfft(get('target', r) - get('target', r).mean(0), axis=0)) ** 2)[(np.fft.rfftfreq(len(get('target', r)), 2.1) > lo) & (np.fft.rfftfreq(len(get('target', r)), 2.1) <= hi)].sum() / (np.abs(np.fft.rfft(get('target', r) - get('target', r).mean(0), axis=0)) ** 2).sum() for lo, hi in fr] for r in runs], 0); print("  share of target variance in these bands", np.round(share, 3))
    for name, sl in (("first third", lambda n: slice(0, n // 3)), ("middle third", lambda n: slice(n // 3, 2 * n // 3)), ("last third", lambda n: slice(2 * n // 3, n)), ("without first 2 min", lambda n: slice(57, n))):
        for k in (1, 0): x, y = gain(lambda p, y, r: pearson(p[sl(len(y))], y[sl(len(y))]).mean(), k); print(f"  {name:20s} day {k + 1}: pop {y.mean():.3f} gain {summ(x - y)}")
    from scipy.stats import rankdata
    for k in (1, 0): x, y = gain(lambda p, y, r: pearson(rankdata(p, axis=0), rankdata(y, axis=0)).mean(), k); print(f"  Spearman day {k + 1}: pop {y.mean():.3f} gain {summ(x - y)}")
    for k in (1, 0): x, y = gain(lambda p, y, r: np.tanh(np.arctanh(pearson(p, y)).mean()), k); print(f"  Fisher z inside a run, day {k + 1}: pop {y.mean():.3f} gain {summ(x - y)}")
if "4" in part:
    print("== 4. duplicates"); F = {}
    for r in U["runs"]:
        y = np.load(f"{D}/fmri/{r}.npz")["roi"].astype(float); F[r] = y
    hi = []
    for a, b in itertools.combinations(U["runs"], 2):
        n = min(len(F[a]), len(F[b])) - 2
        if n < 90: continue
        c = pearson(F[a][2:n], F[b][2:n]).mean()
        hi.append((c, a, b))
    hi.sort(reverse=True); print("  highest mean r over 66 regions between two runs", [(round(float(c), 3), a, b) for c, a, b in hi[:6]]); same = [c for c, a, b in hi if pers(a) == pers(b) and sess(a) != sess(b)]; print("  same person, two days: mean", round(float(np.mean(same)), 4), "max", round(float(np.max(same)), 3), len(same), "pairs")
if "5" in part:
    print("== 5. error instead of r: RMSE of the standardised target with the best scale from the known day is not available; slope-free check with per-run regression"); 
    for k in (1, 0): x, y = gain(lambda p, y, r: 1 - (((y - y.mean(0)) / y.std(0) - (p - p.mean(0))) ** 2).mean(), k); print(f"  explained variance (prediction units as they are) day {k + 1}: pop {y.mean():.3f} day {x.mean():.3f} gain {summ(x - y)}")
    sd = {a: np.mean([get(a, r).std(0).mean() for r in runs]) for a in ("pop", "day", "same", "sham", "shift", "own")}; print("  SD of the predictions", {a: round(float(v), 3) for a, v in sd.items()})
