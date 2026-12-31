"""What estimated volumes do for functional connectivity: half of a scan is hidden, and the correlations between the six regions are computed from the measured half and, in several ways, from the estimate of the hidden half.
    python connect.py SET OUT.json with=DIR without=DIR fmri=DIR [LENGTHS=10,20,40]
Truth: Fisher z of the correlations in the complete scan (volumes 12 on). Error: mean absolute difference from it over the 15 pairs, for each of the two passes (each hides the other half), averaged over passes, scans and then people.
Ways: `measured` drops the hidden volumes; `filled` puts the estimates in their place; `expected` adds to the products of the estimates the covariance that they leave out (E[yy'] = mm' + R; R = covariance of the errors of the same estimate in the hidden volumes of the other people, signals in units of the measured half of their scan).
The same with the global signal regressed out of the regions."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
import json; from score_fill import *
def ci(d): d = np.asarray(d); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return dict(mean=float(d.mean()), low=float(d.mean() - h), high=float(d.mean() + h), smaller=int((d < 0).sum()), n=len(d), p=float(flip(d)))
line = lambda t: f"{t['mean']:+.4f} [{t['low']:+.4f}, {t['high']:+.4f}] {t['smaller']}/{t['n']} smaller, p {t['p']:.5f}"
PAIRS = np.triu_indices(6, 1)
def z_of(C, less):
    if less: C = C[:6, :6] - np.outer(C[:6, 6], C[:6, 6]) / C[6, 6]
    C = C[:6, :6]; d = np.sqrt(np.diag(C)); return np.arctanh(np.clip((C / np.outer(d, d))[PAIRS], -.999, .999))
def moments(M, H=None, R=None):
    """covariance over measured volumes M and estimated volumes H, R added for each estimated one"""
    X = M if H is None else np.concatenate([M, H]); S = X.T @ X + (0 if R is None else len(H) * R); m = X.sum(0) / len(X); return S / len(X) - np.outer(m, m)
if __name__ == "__main__":
    set_, out_, A = sys.argv[1].replace("~", ":"), sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:]); L = [int(v) for v in A.pop("LENGTHS", "10,20,40").split(",")]; runs = runs_of(set_, ["cf2"]); Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; D = {n: load(d) for n, d in A.items()}; res = {}
    for a in L:
        src = {nm: D[d][k] for nm, d, k in (("fMRI alone", "fmri", ("gap", a, "joint", "-")), ("EEG", "without", ("gap", a, "fin", "-")), ("EEG and heart", "with", ("gap", a, "fin", "-")), ("EEG and heart of another scan", "with", ("gap", a, "finsham", "-"))) if d in D and k in D[d]}; names = sorted(set(Y) & set.intersection(*[set(v) for v in src.values()])); part = {}
        for n in names:
            y = Y[n]; idx = (np.arange(len(y)) // a) % 2; fin = np.all([np.isfinite(v[n][0][:, 0]) for v in src.values()], 0)
            for b in (0, 1):
                hid = (idx == b) & fin; mu, sd = y[~hid].mean(0), y[~hid].std(0); part[n, b] = ((y - mu) / sd, hid, {nm: (v[n][0][hid] - mu) / sd for nm, v in src.items()})
        R = {nm: {} for nm in src}                                                                   # person -> covariance of the errors
        for (n, b), (y, hid, x) in part.items():
            for nm in src: e = y[hid] - x[nm]; R[nm].setdefault(person(n), []).append(e.T @ e / len(e))
        R = {nm: {u: np.mean(v, 0) for u, v in q.items()} for nm, q in R.items()}
        for less in (False, True):
            E, S = {}, {}
            for (n, b), (y, hid, x) in part.items():
                T = z_of(moments(y), less); u = person(n); est = {"measured": z_of(moments(y[~hid]), less)}
                for nm in src:
                    est[nm + ", filled"] = z_of(moments(y[~hid], x[nm]), less); est[nm + ", expected"] = z_of(moments(y[~hid], x[nm], np.mean([v for w, v in R[nm].items() if w != u], 0)), less)
                for nm, e in est.items(): E.setdefault(nm, {}).setdefault(u, []).append(np.abs(e - T).mean()); S.setdefault(nm, {}).setdefault(u, []).append((e - T).mean())
            U = sorted(E["measured"]); v = {nm: np.array([np.mean(q[u]) for u in U]) for nm, q in E.items()}; s = {nm: float(np.mean([np.mean(q[u]) for u in U])) for nm, q in S.items()}; tests = {}
            print(f"== {set_}, gaps of {a} volumes{', global signal removed' if less else ''}, {len(U)} people, error in z (mean shift): " + " | ".join(f"{nm} {x.mean():.4f} ({s[nm]:+.3f})" for nm, x in v.items()))
            for p, q in (("EEG and heart, expected", "measured"), ("EEG and heart, expected", "fMRI alone, expected"), ("EEG, expected", "fMRI alone, expected"), ("EEG and heart, expected", "EEG, expected"), ("fMRI alone, expected", "measured"), ("EEG and heart, filled", "measured"), ("EEG and heart of another scan, expected", "fMRI alone, expected")):
                if p in v and q in v: tests[f"{p} minus {q}"] = ci(v[p] - v[q]); print(f"   {p} minus {q}: {line(tests[f'{p} minus {q}'])}")
            res[f"{a}{' less global' if less else ''}"] = dict(people=U, error={nm: x.tolist() for nm, x in v.items()}, shift=s, tests=tests)
    json.dump(res, open(out_, "w"))
