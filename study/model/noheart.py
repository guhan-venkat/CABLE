"""Does the order of the models stay when the heart is taken out of both sides?
    python noheart.py SET OUT.json NAME=KIND:PATH ...        run it from the folder of the model; kinds as in versus.py
Heart rate at lags of 0 to 24 s (six cubic B-splines) is regressed out of every measured and every predicted signal, inside each scan, so that a person's own response curve is removed too.
r per scan and signal, mean of the seven, scans averaged inside a person, then people. The first model is compared with every other one as in versus.py. Beats: EV/heart of heart.py.
Check: the same with the heart rate of the next person in the list (it takes out as many numbers, but not the heart)."""
import os, sys; sys.path[:0] = [os.getcwd()]
from versus import *
from heart_curves import rate, dt
from scipy.interpolate import BSpline
set_, out = sys.argv[1:3]; runs = {r["run"]: r for r in runs_of(set_, ["cf2"])}; Y = {n: r["Ynb"][FIRST:].astype(float) for n, r in runs.items()}; M = {a.split("=", 1)[0]: read(a.split("=", 1)[1], Y) for a in sys.argv[3:]}
ids = sorted(set.intersection(*[set(m) for m in M.values()])); U = sorted({person(n) for _, n in ids}); nxt = {u: U[(k + 1) % len(U)] for k, u in enumerate(U)}; names = sorted({n for _, n in ids})
u = np.arange(0, 24 + dt / 2, dt); k = np.r_[[0] * 3, np.linspace(0, 24, 4), [24] * 3]; B = np.stack([np.nan_to_num(BSpline.basis_element(k[i:i + 5], extrapolate=False)(u)) for i in range(6)])
def lags(n, src):
    g, h = rate(runs[src]); h = h - h[g >= 0].mean(); N = FIRST + len(Y[n]); t = np.arange(N) * runs[n]["tr"]; X = np.stack([np.interp(t, g, np.convolve(h, b)[:len(h)]) for b in B], 1)[FIRST:]; return np.linalg.qr(np.c_[np.ones(len(X)), X])[0]
own = {n: lags(n, n) for n in names}; other = {n: lags(n, next(q for q in names if person(q) == nxt[person(n)])) for n in names}
less = lambda x, Q: x - Q @ (Q.T @ x); ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); a = next(iter(M)); D = {}; share = np.mean([1 - less(Y[n], own[n]).var(0).mean() / Y[n].var(0).mean() for n in names]); share0 = np.mean([1 - less(Y[n], other[n]).var(0).mean() / Y[n].var(0).mean() for n in names])
print(set_, len(U), "people,", len(ids), f"scans; heart rate explains {share:.1%} of the variance of the seven signals inside a scan, another person's {share0:.1%}")
for tag, Q in (("as measured", None), ("without the heart", own), ("another person's heart taken out", other)):
    R = {}
    for m, P in M.items():
        d = {}
        for s, n in ids: p = np.asarray(P[s, n], float); d.setdefault(person(n), {}).setdefault(n, []).append(corr(p, Y[n]) if Q is None else corr(less(p, Q[n]), less(Y[n], Q[n])))
        R[m] = np.array([np.mean([np.mean(v, 0) for v in d[q].values()], 0) for q in U])
    D[tag] = {m: r.round(5).tolist() for m, r in R.items()}; print(tag)
    for m, r in R.items():
        x = r.mean(1); s = f"  {m:12s} r {x.mean():.4f} [{x.mean() - ci(x):.4f}, {x.mean() + ci(x):.4f}]  above zero {(x > 0).sum()}/{len(x)}  " + " ".join(f"{t} {v:.3f}" for t, v in zip(SIG, r.mean(0)))
        if m != a: d = R[a].mean(1) - x; s += f"\n      {a} minus {m}: {d.mean():+.4f} [{d.mean() - ci(d):+.4f}, {d.mean() + ci(d):+.4f}]  p {flip(d):.5f}  better in {(d > 0).sum()}/{len(d)}"
        print(s, flush=True)
json.dump(dict(set=set_, people=U, signals=SIG, heart_share=float(share), heart_share_other=float(share0), r=D), open(out, "w"))
