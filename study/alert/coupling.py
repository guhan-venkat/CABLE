"""Does the relation between scalp theta and the fMRI signal change with alertness?  Confirmatory code (PROTOCOL.md, part A).

    python coupling.py nb|rest|sleep  [--held]        nb: 17 development people (--held: the 5 untouched ones, descriptive)

Per scan: theta = mean 3-7 Hz log power over 26 channels, causal running z (clipped at 3), averaged over lags 3.2, 4.8, 6.4, 8.0 s.
Coupling = Pearson r of that regressor with each target signal.  Alertness = posterior (9-13 Hz minus 3-7 Hz) log power, 5 s causal average, mean over the scan.
No fMRI enters the alertness measure.  People, not scans, are the unit."""
import glob, json, os, re, sys
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from scipy.stats import spearmanr, t as tdist, ttest_1samp, wilcoxon

POST = [6, 7, 8, 9, 14, 15, 19, 20, 21]                       # P3 P4 O1 O2 P7 P8 Pz POz Oz in the 26-channel order
ALLC = list(range(26)); TARGETS = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; TR, BIN, FIRST = 2.1, 0.8, 12
LAGS = [4, 6, 8, 10]; HELD = {"sub07", "sub11", "sub16", "sub18", "sub21"}; EV = Path("/data/evidence/bridge009"); rng = np.random.default_rng(0)

def hold(x):                                                   # gaps held at the last valid value
    x = x.astype(np.float64); ok = np.isfinite(x).all(1); i = np.maximum.accumulate(np.where(ok, np.arange(len(x)), 0)); x = x[i]; x[:np.argmax(ok)] = x[np.argmax(ok)]; return x.reshape(len(x), 26, 22)
def band(P, lo, hi, ch): return P[:, ch, int((lo - 1) / 2):int((hi - 1) / 2)].mean((1, 2))      # bins are 2 Hz wide from 1 Hz
def rz(x): n = np.arange(1, len(x) + 1); m = np.cumsum(x) / n; v = np.cumsum(x ** 2) / n - m ** 2; return np.clip((x - m) / np.sqrt(np.maximum(v, 1e-9) + 1e-9), -3, 3)
def zs(x): return (x - x.mean(0)) / (x.std(0) + 1e-12)
def corr(x, Y): return (zs(x)[:, None] * zs(Y)).mean(0)
def causal_mean(d, tau): a = np.exp(-BIN / tau); return lfilter([1 - a], [1, -a], d) / lfilter([1 - a], [1, -a], np.ones(len(d)))

class Scan:
    def __init__(s, person, name, power, Y):
        P = hold(power); vol = np.arange(FIRST, len(Y)); row = np.clip(np.round(vol * TR / BIN - 0.5).astype(int), 0, len(P) - 1); s.person, s.name, s.vol, s.Y = person, name, vol, zs(Y[vol].astype(np.float64))
        reg = lambda lo, hi, ch: np.mean([(lambda z: np.where(row - l >= 0, z[np.maximum(row - l, 0)], 0.))(rz(band(P, lo, hi, ch))) for l in LAGS], 0)
        s.theta, s.alpha, s.high, s.delta = reg(3, 7, ALLC), reg(9, 13, POST), reg(31, 45, ALLC), reg(1, 3, ALLC)
        s.alert = causal_mean(band(P, 9, 13, POST) - band(P, 3, 7, POST), 5.)[row]
        s.bump = causal_mean(band(P, 9, 13, POST) - .5 * band(P, 5, 9, POST) - .5 * band(P, 13, 17, POST), 5.)[row]; s.alphalev = causal_mean(band(P, 9, 13, POST), 5.)[row]

def load(which, held=False):
    out = []
    if which == "nb":
        t = np.load("/data/bench/targets.npz")
        for p in sorted(glob.glob(str(EV / "feat2/*.npz"))):
            n = Path(p).stem; sub = n.split("-scan")[0]
            if (sub in HELD) == held: out.append(Scan(sub, n, np.load(p)["cf2"], t[f"Ynb|{n}"]))
    else:
        d, f = (Path(os.environ[f"{k}_{which.upper()}"]) for k in ("CACHE", "FMRI")); print(which, "features and targets from", d, "| head movement from", f, flush=True)      # e.g. CACHE_REST=/data/evidence2/bridge009/ds003768/cache3 FMRI_REST=/data/fmri2/rest
        for p in sorted(d.glob("*.npz")):
            a, b = re.match(r"sub-?(\d+)-(?:run|scan)(\d+)", p.stem).groups(); sub, run = f"sub-{int(a):02d}", int(b); fd = np.load(next(q for q in (f / f"{sub}-run{run}.npz", f / f"{sub}_run-{run}.npz") if q.exists()))["fd"]
            if fd.max() > 3 or fd.mean() > .5: print("excluded for motion:", which, p.stem, round(float(fd.max()), 1)); continue
            z = np.load(p); out.append(Scan(sub, f"{sub}|task-{which}_run-{run}", z["v26_cf2"], z["Ynb"]))
    return out

def by_person(scans, f): U = sorted({s.person for s in scans}); return U, np.array([np.mean([f(s) for s in scans if s.person == u], 0) for u in U])
def partial(x, Y, C): C = np.c_[np.ones(len(x)), C]; r = lambda a: a - C @ np.linalg.lstsq(C, a, rcond=None)[0]; return corr(r(x), r(Y))
def rho_test(a, c, n=10000):
    r = spearmanr(a, c)[0]; null = np.array([spearmanr(rng.permutation(a), c)[0] for _ in range(n)]); k = rng.integers(0, len(a), (n, len(a))); b = np.array([spearmanr(a[i], c[i])[0] for i in k])
    return dict(rho=round(float(r), 3), p_one_sided=round(float((1 + (null <= r).sum()) / (n + 1)), 5), ci95=np.nanpercentile(b, [2.5, 97.5]).round(3).tolist())
def mean_test(x, n=10000):
    x = np.asarray(x); h = tdist.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); sg = (rng.choice([-1, 1], (n, len(x))) * np.abs(x)).mean(1) if False else (rng.choice([-1, 1], (n, len(x))) * x).mean(1)
    return dict(mean=round(float(x.mean()), 3), ci95=np.round([x.mean() - h, x.mean() + h], 3).tolist(), n=len(x), positive=int((x > 0).sum()), p_one_sided=round(float((1 + (sg >= x.mean()).sum()) / (n + 1)), 5))

def between(scans, tag):
    U, A = by_person(scans, lambda s: s.alert.mean()); _, C = by_person(scans, lambda s: corr(s.theta, s.Y)); g = TARGETS.index("global"); res = dict(test="A1 between people", data=tag, people=len(U), scans=len(scans), primary_global=rho_test(A, C[:, g]))
    res["others"] = {t: rho_test(A, C[:, j], 4000) for j, t in enumerate(TARGETS) if t != "global"}
    o = np.argsort(A); k = len(U) // 3; res["A2 thirds, global"] = dict(least_alert=mean_test(C[o[:k], g]), most_alert=mean_test(-C[o[-k:], g])); res["A2 thirds, thalamus"] = dict(least_alert=mean_test(C[o[:k], 5]), most_alert=mean_test(-C[o[-k:], 5]))
    _, Cp = by_person(scans, lambda s: partial(s.theta, s.Y, np.c_[s.alpha, s.high])); _, B = by_person(scans, lambda s: s.bump.mean()); _, L = by_person(scans, lambda s: s.alphalev.mean()); _, Cd = by_person(scans, lambda s: corr(s.delta, s.Y)); _, Ca = by_person(scans, lambda s: corr(s.alpha, s.Y))
    h = lambda s: len(s.vol) // 2; _, A1 = by_person(scans, lambda s: s.alert[:h(s)].mean()); _, C2 = by_person(scans, lambda s: corr(s.theta[h(s):], s.Y[h(s):]))
    f = lambda a, c: round(float(spearmanr(a, c)[0]), 3); res["controls, global rho"] = dict(alpha_and_31_45Hz_removed=f(A, Cp[:, g]), alertness_from_alpha_bump=f(B, C[:, g]), alertness_from_alpha_level=f(L, C[:, g]), alertness_first_half_coupling_second_half=f(A1, C2[:, g]), delta_instead_of_theta=f(A, Cd[:, g]), alpha_instead_of_theta=f(A, Ca[:, g]))
    res["person"] = {u: dict(alert=round(float(a), 3), coupling=c.round(3).tolist()) for u, a, c in zip(U, A, C)}; return res

def stages(scans, tag):
    """A3: same person, sleep (N1, N2, N3) against wake; stage of a volume = 30 s epoch containing the time 5.6 s earlier"""
    lab = {}
    for p in glob.glob("/data/stages/*.tsv"):
        for l in open(p).read().splitlines()[1:]:
            a = re.fullmatch(r"(?:\d+\s+)?(task-\S+)\s+(\d+)\s+(.+?)\s*", l); lab[(Path(p).stem[:6] + "|" + a[1], int(a[2]))] = a[3]
    def pooled(sc, keep, reg):
        sxy, sxx, syy, n = 0, 0, 0, 0
        for s in sc:
            st = np.array([lab.get((s.name, int((k * TR - 5.6) // 30) * 30), "") for k in s.vol]); m = np.isin(st, keep)
            if m.sum() < 30: continue
            x = getattr(s, reg)[m]; x = x - x.mean(); y = s.Y[m] - s.Y[m].mean(0); sxy = sxy + x @ y; sxx += x @ x; syy = syy + (y ** 2).sum(0); n += int(m.sum())
        return (sxy / np.sqrt(sxx * syy), n) if n >= 60 else (None, n)
    U = sorted({s.person for s in scans}); D, W, S, use = [], [], [], []
    for u in U:
        sc = [s for s in scans if s.person == u]; w, nw = pooled(sc, ["W"], "theta"); sl, ns = pooled(sc, ["1", "2", "3"], "theta")
        if w is not None and sl is not None: D.append(sl - w); W.append(w); S.append(sl); use.append(u)
    D, W, S = map(np.array, (D, W, S)); g = 6; res = dict(test="A3 sleep minus wake, same person", data=tag, people=len(use), primary_global=mean_test(D[:, g]), others={t: mean_test(D[:, j]) for j, t in enumerate(TARGETS) if j != g}, wake={t: mean_test(W[:, j]) for j, t in enumerate(TARGETS)}, asleep={t: mean_test(S[:, j]) for j, t in enumerate(TARGETS)})
    _, A = by_person([s for s in scans if s.person in use], lambda s: s.alert.mean()); res["between people, wake volumes only, global rho"] = rho_test(A, W[:, g]); res["by stage"] = {}
    for k in ("W", "1", "2"):
        v = [pooled([s for s in scans if s.person == u], [k], "theta")[0] for u in U]; v = np.array([x for x in v if x is not None]); res["by stage"][k] = {t: mean_test(v[:, j]) for j, t in enumerate(TARGETS) if j in (5, 6)} if len(v) > 4 else len(v)
    res["person"] = {u: dict(wake=w.round(3).tolist(), asleep=s.round(3).tolist()) for u, w, s in zip(use, W, S)}; return res

if __name__ == "__main__":
    which = sys.argv[1]; held = "--held" in sys.argv; scans = load(which, held); out = [between(scans, which + ("_held" if held else ""))]
    if which in ("rest", "sleep"): out.append(stages(scans, which))
    for r in out: print(json.dumps({k: v for k, v in r.items() if k != "person"}, indent=1))
    Path("/data/out").mkdir(exist_ok=True); json.dump(out, open(f"/data/out/coupling_{which}{'_held' if held else ''}.json", "w"))
