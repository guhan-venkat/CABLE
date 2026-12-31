"""Scores of personal.py.  python score_personal.py SET DIR [held|dev|all] [minutes for the common test part, default: the longest that every scan has]

first|m    calibration on the first m minutes; every arm, the population model too, is scored on the same later part of the scan (from the end of the longest calibration plus a 10-volume gap)
other|k    calibration on k other scans of the same kind; whole scan scored.   rest: calibration on all rest scans, sleep scans scored
Score = r per scan and signal, mean of the signals, scans averaged inside a person, then people. Differences are within person; p = two-sided sign flip (exact up to 20 people, else 100,000 draws); interval = 95% t interval over people."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from cablea import *
from scipy.stats import t as tdist
GAP = 10
def flip(d):
    d = np.asarray(d, float); n = len(d)
    if n <= 20: S = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1; return float(np.mean(np.abs(S @ d) >= abs(d.sum()) - 1e-12))
    S = np.random.default_rng(0).choice([-1, 1], (100000, n)); return float((1 + np.sum(np.abs(S @ d) >= abs(d.sum()) - 1e-12)) / 100001)
def table(set_, dir_, who="all", M=None):
    runs = runs_of(set_, ["cf2"]); tr_s = runs[0]["tr"]; assert all(r["tr"] == tr_s for r in runs); Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; P = {}
    for f in sorted(Path(dir_).glob("*.npz")):
        z = np.load(f)
        for k in z.files: a, n = k.split("|"); P.setdefault(a, {}).setdefault(n, []).append(z[k])
    keep = {n for n in P["pop"] if who == "all" or (n.split("-scan")[0] in HELD) == (who == "held")}; mins = sorted({int(a[5:]) for a in P if a.startswith("first")}); ok = {m: {n for n in P[f"first{m}"]} & keep for m in mins}
    M = M or max([m for m in mins if ok[m] == keep], default=0); start = int(round(M * 60 / tr_s)) + GAP if M else 0; person = lambda n: n.replace("sleep_", "").split("-scan")[0]; rows = []
    def per(arm, names, a0):                                                # repeated splits: predictions of a scan are scored one by one, then averaged
        d = {}
        for n in names: d.setdefault(person(n), []).append(np.mean([corr(p[a0:], Y[n][a0:]).mean() for p in P[arm][n]]))
        return {u: np.mean(v) for u, v in d.items()}
    for arm in P:
        if arm == "pop" or arm.startswith(("own-", "sham-")): continue
        names = sorted(set(P[arm]) & keep); a0 = 0
        if arm.startswith("first"):
            if int(arm[5:]) > M: continue
            a0 = start
        if not names: continue
        b, s = per("pop", names, a0), per(arm, names, a0); us = sorted(s); d = np.array([s[u] - b[u] for u in us]); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); ex = []
        for other in ("own-", "sham-"):
            q = per(other + arm, sorted(set(P.get(other + arm, {})) & set(names)), a0); ex.append(np.mean([q[u] for u in us if u in q]) if q else np.nan)
        rows.append(dict(arm=arm, people=len(us), scans=len(names), population=np.mean([b[u] for u in us]), personal=np.mean([s[u] for u in us]), own_only=ex[0], sham=ex[1], gain=d.mean(), lo=d.mean() - h, hi=d.mean() + h, p=flip(d), better=int((d > 0).sum())))
    return rows, M
if __name__ == "__main__":
    rows, M = table(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "all", int(sys.argv[4]) if len(sys.argv) > 4 else None); print(f"{sys.argv[1]}: 'first' arms are scored after minute {M} plus {GAP} volumes")
    for r in sorted(rows, key=lambda r: (r["arm"][:4], int("".join(c for c in r["arm"] if c.isdigit()) or 0))): print(f"{r['arm']:9s} people {r['people']:3d} scans {r['scans']:3d}  population {r['population']:.4f}  personal {r['personal']:.4f}  own data only {r['own_only']:.4f}  another person's data {r['sham']:.4f}   gain {r['gain']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  p {r['p']:.5f}  better in {r['better']}/{r['people']}")
