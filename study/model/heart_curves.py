"""Heart rate alone with published response curves, nothing trained: the curve of Chang et al. 2009 and the curve fitted by Kassinopoulos and Mitsis 2019 on 41 other people.
    EVIDENCE=... python heart_curves.py SET OUT.json          SET as in cablea.py (C1a, C3, C4, "ZS:nb+rest>ucl": the test people are scored)
Beats: EV/heart/{set}/{run}.npz of heart.py. Heart rate every 0.1 s, convolved with the curve; r from volume 12 on against the targets, as everywhere else. The first 24 s before the scan are filled with the first value.
Curve of 2019: gamma functions f(t; a, d) = t^(sqrt(a)/d) exp(-t/(sqrt(a) d)), scaled to a peak of 1, f(t; 3.1, 2.5) - 1.1 f(t; 5.6, 0.9): the parameters in the authors' released code (PRF_estimation, M2_PRF_pop.m)."""
import json, sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from heart import *
from scipy.stats import t as tdist
SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; dt = .1; u = np.arange(0, 60, dt)
def gam(a, d): x = u ** (np.sqrt(a) / d) * np.exp(-u / (np.sqrt(a) * d)); return x / x.max()
CURVES = {"chang2009": .6 * u ** 2.7 * np.exp(-u / 1.6) - 16 / np.sqrt(2 * np.pi * 9) * np.exp(-(u - 12) ** 2 / 18), "kassinopoulos2019": gam(3.1, 2.5) - 1.1 * gam(5.6, .9)}
def rate(r):
    t, _ = beats(r); rr = np.diff(t); ok = (rr > .4) & (rr < 1.8); t, v = t[1:][ok], 60 / rr[ok]; g = np.arange(-24, len(r["Ynb"]) * r["tr"] + 5, dt); return g, np.interp(g, t, v)
def ci(d): d = np.asarray(d); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():.4f} [{d.mean() - h:.4f}, {d.mean() + h:.4f}] above zero {int((d > 0).sum())}/{len(d)}"
if __name__ == "__main__":
    set_ = sys.argv[1]; runs = runs_of(set_, ["cf2"]); S = splits_of(set_, runs, "tv"); test = sorted({i for _, te in S.values() for i in te}); out = dict(set=set_, r={}); cor = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    H = {i: rate(runs[i]) for i in test}; subs = sorted({runs[i]["sub"] for i in test}); nxt = {u: subs[(k + 1) % len(subs)] for k, u in enumerate(subs)}
    for name, c in CURVES.items():
        for who in ("own", "other"):                                         # other: the heart of the next person of the same set (control)
            P = {}
            for i in test:
                r = runs[i]; j = i if who == "own" else next(q for q in test if runs[q]["sub"] == nxt[r["sub"]]); g, h = H[j]; x = np.convolve(h - h[g >= 0].mean(), c)[:len(h)]; n = min(len(r["Ynb"]), len(runs[j]["Ynb"])); x = np.interp(np.arange(n) * r["tr"], g, x)[FIRST:]
                P.setdefault(r["sub"], []).append([cor(x, r["Ynb"][FIRST:n, q].astype(float)) for q in range(7)])
            m = np.array([np.mean(P[u], 0) for u in subs]); out["people"] = subs; out["r"][name if who == "own" else name + ", another person's heart"] = m.tolist()
            print(set_, name, who, "mean of seven", ci(m.mean(1)), "| global", ci(m[:, 6]), "|", " ".join(f"{s} {x:.3f}" for s, x in zip(SIG, m.mean(0))), flush=True)
    json.dump(out, open(sys.argv[2], "w"))
