"""Part P, questions 1 and 5: what every input adds, also without the global signal and by the speed of the fMRI (NATVIEW, stored predictions of ../model/body/natview.py, people never seen by the models).
    python body_regions.py OUT.json DIR [DIR ...]      run it from the folder of the model, EVIDENCE with NATVIEW; every DIR is scored on its own runs
all: mean of the seven signals.  regions: six regions, the measured global signal taken out of the measured regions and each model's own global signal out of its predicted regions.  Bands: both sides band-passed."""
import os, sys; sys.path[:0] = [os.getcwd()]
from cablea import *
from scipy.stats import t as tdist
BANDS = {"0 to .05 Hz": (0, .05), ".05 to .1 Hz": (.05, .1), ".1 to .15 Hz": (.1, .16)}; rng = np.random.default_rng(0)
less = lambda x: (lambda z: z[:, :6] - z[:, 6:] * (z[:, :6] * z[:, 6:]).mean(0))(zs(np.asarray(x, float)))
def band(x, tr, lo, hi): n = len(x); F = np.fft.rfft(x - x.mean(0), axis=0); f = np.fft.rfftfreq(n, tr); F[(f < lo) | (f >= hi) | (f == 0)] = 0; return np.fft.irfft(F, n, axis=0)
def test(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); s = np.abs((rng.choice([-1., 1.], (100000, len(d))) * d).mean(1)); return dict(mean=round(float(d.mean()), 4), low=round(float(d.mean() - h), 4), high=round(float(d.mean() + h), 4), up=int((d > 0).sum()), n=len(d), p=float((1 + (s >= abs(d.mean()) - 1e-12).sum()) / 100001))
PAIRS = [("heart+breath+eye", "eeg+heart+breath+eye", "EEG on top of heart, breathing and eye"), ("heart+breath", "eeg+heart+breath", "EEG on top of heart and breathing"), ("heart", "eeg+heart", "EEG on top of the heart"), ("eeg+breath", "eeg+heart+breath", "heart on top of EEG and breathing"), ("eeg", "eeg+heart", "heart on top of EEG"), ("eeg+heart", "eeg+heart+breath", "breathing on top of EEG and heart"), ("eeg+heart+breath", "eeg+heart+breath+eye", "eye on top of the rest")]
R = {r["run"]: (r["Ynb"][FIRST:].astype(np.float64), r["tr"]) for r in runs_of("CV8:nat", ["cf2"])}; res = {}
for D in sys.argv[2:]:
    P = {}
    for f in sorted(Path(D).glob("cv*.npz")):
        z = np.load(f)
        for k in z.files:
            if "|" in k and "~" not in k: a, n = k.split("|"); P.setdefault(a, {})[n] = z[k].astype(float)
    N = sorted(P["eeg"]); who = lambda n: n.split(":")[1].split("-scan")[0]; U = sorted({who(n) for n in N}); V = {}
    for a, p in P.items():
        S = {n: dict(all=corr(p[n], R[n][0]).mean(), regions=corr(less(p[n]), less(R[n][0])).mean(), **{b: corr(band(p[n], R[n][1], *q), band(R[n][0], R[n][1], *q)).mean() for b, q in BANDS.items()}) for n in N}
        V[a] = {m: np.array([np.mean([S[n][m] for n in N if who(n) == u]) for u in U]) for m in S[N[0]]}
    print(f"== {D}: {len(N)} runs, {len(U)} people"); M = list(V["eeg"])
    for a in V: print(f"{a:26s}" + "  ".join(f"{m} {V[a][m].mean():.3f}" for m in M))
    T = {}
    for a, b, name in PAIRS:
        if a in V and b in V:
            T[name] = {m: test(V[b][m] - V[a][m]) for m in M}; print(f"{name}: " + "; ".join(f"{m} {t['mean']:+.3f} [{t['low']:+.3f}, {t['high']:+.3f}] {t['up']}/{t['n']} p {t['p']:.4f}" for m, t in T[name].items()))
    res[Path(D).name] = dict(runs=len(N), people=U, r={a: {m: np.round(x, 5).tolist() for m, x in v.items()} for a, v in V.items()}, tests=T)
json.dump(res, open(sys.argv[1], "w"))
