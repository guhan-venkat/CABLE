"""Is the clock of the fMRI the clock of the EEG? The checkerboard gives an answer without relating the two to each other: each is set against the stimulus alone.   python checker_timing.py OUT.json
Stimulus: 12 Hz checkerboard, 20 s and 20 s of rest in turn, five times (paper); marker S1 in the EEG file. Time is counted from S1. The EEG shows that rest comes first: flicker from 20 to 40 s of every cycle.
 EEG   power at 12 and 24 Hz over the neighbouring frequencies, O1 Oz O2 POz, windows of 4 s, every second         -> when does the flicker start and stop?
 fMRI  occipital pole per volume (volume k acquired around k TR + TR / 2 after trigger 0), six motion courses and a parabola taken out   -> against that flicker convolved with the standard double-gamma response
Reported: the shift of the fMRI that fits best (0 = the standard delay). A clock error of one volume would move it by 2.1 s, forgetting the two unsaved volumes by 4.2 s."""
import json, sys
import numpy as np, runs as N; from scipy.special import gammaln
R = {r["run"]: r for r in N.runs()}; E, F, each = [], [], {}; T = np.arange(-8, 206, 1.); fine = np.arange(-20, 260, .1)
box = ((fine >= 0) & (fine < 200) & (fine % 40 >= 20)).astype(float); th = np.arange(0, 32, .1); g = lambda a: np.exp((a - 1) * np.log(np.maximum(th, 1e-9)) - th - gammaln(a)) * (th > 0); model = np.convolve(box, g(6) - g(16) / 6)[:len(fine)] * .1
for n in sorted(R):
    if N.task(n) != "checker": continue
    try: e, f, L = np.load(f"/data/nat/eeg/{n}.npz"), np.load(f"/data/nat/fmri/{n}.npz"), json.load(open(f"/data/nat/eeg/log/{n}.json"))
    except FileNotFoundError: continue
    s1 = (R[n]["s1"][0] - L["p0"]) / 5000; ch = [str(c) for c in e["channels"]]; x = e["eeg"][[ch.index(c) for c in ("O1", "Oz", "O2", "POz") if c not in set(map(str, e["bad"]))]].astype(float); v = []
    for t in T:
        a = int((s1 + t - 2) * 250)
        if a < 0 or a + 1000 > x.shape[1]: v.append(np.nan); continue
        w = x[:, a:a + 1000]; P = np.abs(np.fft.rfft((w - w.mean(1, keepdims=True)) * np.hanning(1000), axis=1)) ** 2; q = lambda h: P[:, h * 4] / ((P[:, h * 4 - 6:h * 4 - 2].mean(1) + P[:, h * 4 + 3:h * 4 + 7].mean(1)) / 2); v.append(np.log(q(12) * q(24)).mean())
    y = f["roi"][:, [str(k) for k in f["roi_names"]].index("Occipital pole")].astype(float); k = np.arange(len(y)); m = f["motion"] - f["motion"].mean(0); Z = np.c_[np.ones(len(k)), k / len(k), (k / len(k)) ** 2, m]; y = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]; y /= y.std(); tv = k * 2.1 + 1.05 - s1
    E.append(v); F.append(np.interp(T, tv, y)); D = np.arange(-10, 10.01, .1); c = [np.corrcoef(y[2:], np.interp(tv[2:] - d, fine, model))[0, 1] for d in D]; on = np.array([t >= 0 and t < 200 and 23 <= t % 40 <= 37 for t in T]); off = np.array([t >= 0 and t < 200 and 3 <= t % 40 <= 17 for t in T]); each[n] = dict(s1=round(float(s1), 2), shift=round(float(D[int(np.argmax(c))]), 1), r=round(float(max(c)), 2), eeg_on_minus_off=round(float(np.nanmean(np.array(v)[on]) - np.nanmean(np.array(v)[off])), 2))
ok = [n for n in each if .5 < each[n]["s1"] < 5]; I = [i for i, n in enumerate(each) if n in ok]; fold = lambda X: np.array([np.nanmean([X[I][:, (T >= 0) & (T < 200)][:, k + 40 * c] for c in range(5)]) for k in range(40)]); e, f = fold(np.array(E)), fold(np.array(F)); half = lambda v, lo, hi: float(np.interp(.5, (v[lo:hi + 1] - v[3:17].mean()) / (v[24:38].mean() - v[3:17].mean()), np.arange(lo, hi + 1)))
sh = np.array([each[n]["shift"] for n in ok if each[n]["r"] > .3]); rng = np.random.default_rng(0); b = np.median(sh[rng.integers(0, len(sh), (5000, len(sh)))], 1)
out = dict(runs=len(each), used=len(ok), eeg_half_rise_s=round(half(e, 17, 23), 2), fmri_response_runs=len(sh), shift_median=float(np.median(sh)), shift_ci=[round(float(q), 2) for q in np.quantile(b, [.025, .975])], shift_quartiles=[round(float(q), 2) for q in np.quantile(sh, [.25, .75])], eeg_cycle=np.round(e[::2], 2).tolist(), occipital_pole_cycle=np.round(f[::2], 2).tolist(), eeg_better_in_flicker=sum(each[n]["eeg_on_minus_off"] > 0 for n in ok), each=each)
print({k: v for k, v in out.items() if k != "each"}); print({n: list(v.values()) for n, v in each.items()}); json.dump(out, open(sys.argv[1], "w"), indent=0)
