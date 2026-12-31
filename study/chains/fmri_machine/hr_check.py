"""Independent check of the heart-rate result on ds003768 rest: no training, the published cardiac response function (Chang et al. 2009), beats read again from the files."""
import numpy as np, sys
from pathlib import Path
from scipy.stats import t as tdist
E, F, B = Path("/data/eeg2b/rest"), Path("/data/fmri2/rest"), Path("/data/evidence4/bridge009/ds003768")
NAMES = ["cuneus", "heschl", "mfg", "precun", "putamen", "thal", "global"]
sys.path[:0] = ["/data/code/model14"]
from cablea import runs_of, FIRST
R = runs_of("C3", ["cf2"]); rng = np.random.default_rng(0)
def hr(run, n, tr):
    s, k = run.split(":")[-1].split("-scan"); z = np.load(E / f"sub-{s[3:]}_run-{int(k)}.npz", allow_pickle=True)
    p = np.sort(z["rpeaks"].astype(float)) - float(np.asarray(z["trig"])[0]); rr = np.diff(p); ok = (rr > .4) & (rr < 1.8); t, v = p[1:][ok], 60 / rr[ok]
    g = np.arange(-40, n * tr + 10, .5); m = np.array([np.median(v[np.abs(t - a) < 3]) if (np.abs(t - a) < 3).sum() >= 2 else np.nan for a in g]); q = np.isfinite(m); return g, np.interp(g, g[q], m[q]), len(p), 1 - ok.mean()
u = np.arange(0, 30, .5); crf = .6 * u ** 2.7 * np.exp(-u / 1.6) - 16 / np.sqrt(2 * np.pi * 9) * np.exp(-(u - 12) ** 2 / 18)
def drop(x, k=3): t = np.linspace(-1, 1, len(x)); P = np.polynomial.polynomial.polyvander(t, k); return x - P @ np.linalg.lstsq(P, x, rcond=None)[0]
cor = lambda a, b: float(np.corrcoef(a, b)[0, 1])
def ci(v): v = np.asarray(v); h = tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return f"{v.mean():+.3f} [{v.mean()-h:+.3f}, {v.mean()+h:+.3f}] {int((v>0).sum())}/{len(v)}"
P, Y, S = {}, {}, {}
for r in R:
    n = len(r["Ynb"]); g, h, k, bad = hr(r["run"], n, r["tr"]); c = np.convolve(h - h.mean(), crf)[:len(h)]; tv = np.arange(n) * r["tr"]; P[r["run"]] = (np.interp(tv, g, c)[FIRST:], h, bad); Y[r["run"]] = r["Ynb"][FIRST:].astype(float); S[r["run"]] = r["sub"]
def people(f): o = {}; [o.setdefault(S[n], []).append(f(n)) for n in Y]; return np.array([np.mean(o[s], 0) for s in sorted(o)])
own = people(lambda n: [cor(P[n][0], Y[n][:, j]) for j in range(7)]); N = sorted(Y); far = {n: next(m for m in N[N.index(n) + 1:] + N if S[m] != S[n]) for n in N}
def other(n): a = P[far[n]][0]; L = min(len(a), len(Y[n])); return [cor(a[:L], Y[n][:L, j]) for j in range(7)]
sw = people(other); det = people(lambda n: [cor(drop(P[n][0]), drop(Y[n][:, j])) for j in range(7)])
print("runs", len(Y), "people", len(own), "| share of implausible beat intervals, mean", round(float(np.mean([P[n][2] for n in P])), 3), "worst", round(float(max(P[n][2] for n in P)), 3))
print("published heart response, no training, mean of 7:", ci(own.mean(1))); print("  global signal:", ci(own[:, 6])); print("  by signal", {a: round(float(b), 3) for a, b in zip(NAMES, own.mean(0))})
print("  slow drifts (cubic) taken out of both sides:", ci(det.mean(1))); print("  another person's heart:", ci(sw.mean(1)))
