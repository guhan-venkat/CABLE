"""Scores of fill.py.   python score_fill.py SET DIR[,DIR2] [all|held|dev]        DIR2: the fills from fMRI alone (fmri_only.py). REF=joint compares the gap tasks with that fill instead of `plain`
r per scan and signal over the predicted volumes, mean of the signals, scans averaged inside a person, then people. Error = root mean square in units of the scan's SD. Inside = r after the mean of every hidden stretch is taken out of prediction and signal (stretches of at least 3 volumes), in brackets the same for the rival.
Gap tasks hide each half of the scan in turn: r and error are taken inside each of the two passes and averaged. Over both passes together the two halves would carry offsets of opposite
sign (each pass is centred on the mean of its own visible half), which lowers r, most of all without EEG.
Every arm is compared on the same volumes and people: gap, gapother, sparse and motion with 'plain' (the surrounding fMRI without EEG), all others with the population model.
'first' tasks use only volumes later than the longest calibration that every scan allows, plus 10."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from score_personal import *
person = lambda n: n.replace("sleep_", "").split("-scan")[0]; REF = __import__("os").environ.get("REF", "plain")
def load(dir_):
    P = {}
    for f in [f for d in str(dir_).split(",") for f in sorted(Path(d).glob("*.npz"))]:
        z = np.load(f)
        for k in z.files:
            t, a, arm, tag, n = k.split("|")
            if "," in str(dir_) and arm in ("line", "plain") and f.parent == Path(str(dir_).split(",")[0]): continue                # both folders have these two fills
            P.setdefault((t, int(a), arm, tag), {}).setdefault(n, []).append(z[k])
    return P
def one(p, y, a0, k, tr_s):
    """k = (task, amount, ...). Predictions of pop, first, other and rest are in SD units of the known fMRI (the whole scan, or its first minutes) and are brought to the units of the target; gap and sparse are in them already"""
    ok = np.isfinite(p[:, 0]); ok[:a0] = False
    if k[0] in ("pop", "first", "other", "rest"): kn = y[:int(round(k[1] * 60 / tr_s))] if k[0] == "first" else y; p = p * kn.std(0) + kn.mean(0)
    passes = [ok & ((np.arange(len(y)) // k[1]) % 2 == b) for b in (0, 1)] if k[0] in ("gap", "gapother") else [ok]
    def inside(m):
        """r of what happens inside the hidden stretches: the mean of every stretch is taken out of the prediction and of the signal"""
        e = np.diff(np.r_[0, m.astype(int), 0]); w = np.zeros(len(m), int); w[np.where(e[:-1] == 1)[0]] = 1; w = np.cumsum(w) * m; a, b = p.copy(), y.copy()
        for k_ in range(1, w.max() + 1): q = w == k_; a[q] -= a[q].mean(0); b[q] -= b[q].mean(0)
        long = m & (np.bincount(w)[w] > 2); return corr(a[long], b[long]).mean() if long.sum() > 20 else np.nan
    return np.mean([(corr(p[m], y[m]).mean(), (np.sqrt(((p - y)[m] ** 2).mean(0)) / y.std(0)).mean(), inside(m) if k[0] in ("gap", "gapother", "sparse", "motion", "motionx") else np.nan) for m in passes], 0)
def rows_of(set_, dir_, who="all"):
    runs = runs_of(set_, ["cf2"]); tr_s = runs[0]["tr"] if ":" not in set_ else TRS[mixed(set_)[1][-1][0]]; Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; P = load(dir_); popk = ("pop", 0, "full", "-"); fin = lambda p: np.isfinite(p[:, 0])
    for k in [k for k in P if k[2] == "own"]: P[k[0], k[1], "half", k[3]] = {n: [np.where(fin(o)[:, None], (p + o / o[fin(o)].std(0) * p[fin(o)].std(0)) / 2, np.nan) for p, o in zip(P[popk][n], v)] for n, v in P[k].items()}
    keep = {n for n in P[popk] if who == "all" or (person(n) in HELD) == (who == "held")}
    mins = sorted({k[1] for k in P if k[0] == "first"}); full = [m for m in mins if any(set(P[k]) & keep == keep for k in P if k[:3] == ("first", m, "full"))]; M = max(full, default=0); start = int(round(M * 60 / tr_s)) + GAP; memo = {}
    def per(k, names, a0):
        d = {}
        for n in names:
            if (k, n, a0) not in memo: memo[k, n, a0] = np.mean([one(p, Y[n], a0, k, tr_s) for p in P[k][n]], 0)
            d.setdefault(person(n), []).append(memo[k, n, a0])
        return {u: np.mean(v, 0) for u, v in d.items()}
    out = []
    for k in sorted(P, key=lambda k: (k[0], k[2] != "full", k[2], k[3], k[1])):
        if k[0] == "pop" or k[2].startswith(("cover", "weights", "evidence", "fin", "ev", "g")) or (k[0] == "first" and k[1] > M): continue
        names = sorted(set(P[k]) & keep); a0 = start if k[0] == "first" else 0; gap = k[0] in ("gap", "gapother", "sparse", "motion", "motionx"); ref = (k[0].replace("other", "").replace("motionx", "motion"), k[1], REF, "-") if gap else popk
        if not names or ref not in P: continue
        s, b, q = per(k, names, a0), per(ref, names, a0), per(popk, names, a0); us = sorted(s); d = np.array([s[u][0] - b[u][0] for u in us]); h = tdist.ppf(.975, max(1, len(d) - 1)) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan; c = P.get((k[0], k[1], "cover", k[3]), {})
        cov = np.mean([np.mean([np.mean(c[n]) for n in names if person(n) == u]) for u in us]) if k[2] == "full" and all(n in c for n in names) else np.nan
        out.append(dict(task=k[0], amount=k[1], arm=k[2], tag=k[3], people=len(us), r=np.mean([s[u][0] for u in us]), err=np.mean([s[u][1] for u in us]), within=np.mean([s[u][2] for u in us]), refwithin=np.mean([b[u][2] for u in us]), pop=np.mean([q[u][0] for u in us]), ref=np.mean([b[u][0] for u in us]), referr=np.mean([b[u][1] for u in us]), diff=d.mean(), lo=d.mean() - h, hi=d.mean() + h, p=flip(d), better=int((d > 0).sum()), cover=cov, each={u: [float(s[u][0]), float(b[u][0]), float(q[u][0])] for u in us}))
    return out, M
if __name__ == "__main__":
    rows, M = rows_of(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "all"); print(f"{sys.argv[1]}   'first' scored after minute {M} plus {GAP} volumes")
    for r in rows: print(f"{r['task']:8s} {r['amount']:3d} {r['arm']:5s} {r['tag']:9s} people {r['people']:3d}  r {r['r']:.4f}  error {r['err']:.3f}  inside {r['within']:.3f} ({r['refwithin']:.3f})  pop {r['pop']:.4f}  minus {REF if r['task'] in ('gap', 'gapother', 'sparse', 'motion') else 'population'} ({r['ref']:.3f}) {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  p {r['p']:.5f}  better {r['better']}/{r['people']}" + (f"  in 95% range {100 * r['cover']:.1f}%" if r["cover"] == r["cover"] else ""))
