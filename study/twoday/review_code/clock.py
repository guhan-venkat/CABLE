"""Time zero without any fitted model. Own code.
 a  checkerboard: 12 and 24 Hz power of the occipital EEG, every 0.1 s, convolved with the standard double-gamma response, against the occipital pole; r after moving the EEG by whole volumes
 b  resting runs, films, Inscapes: alpha power (8-12 Hz, occipital) against 5 signals; r at EEG leads of -8 to 20 s
 c  the same EEG noise that head movement makes against the displacement, each run alone, at whole-volume shifts: runs that do not peak near 0"""
import json, numpy as np, sys
from scipy.signal import butter, sosfiltfilt
from scipy.special import gammaln
from engine import U, RUNS, TESTED, who, ses, task
D = "/data/nat"; h = np.arange(0, 32, .1); g = lambda a: np.where(h > 0, np.exp((a - 1) * np.log(np.maximum(h, 1e-9)) - h - gammaln(a)), 0); hrf = g(6) - g(16) / 6; part = sys.argv[1]
def clean(y, m=None):
    k = np.linspace(-1, 1, len(y)); C = np.stack([k ** i for i in range(4)], 1); C = C if m is None else np.c_[C, m - m.mean(0)]; return y - C @ np.linalg.lstsq(C, y, rcond=None)[0]
def env(x, lo, hi, fs=250): y = sosfiltfilt(butter(4, [lo, hi], "band", fs=fs, output="sos"), x, axis=1); n = y.shape[1] // 25; return np.log((y[:, :n * 25].reshape(len(y), n, 25) ** 2).mean(2).mean(0) + 1e-3)      # one value per 0.1 s
def at(x, t): return np.interp(t, (np.arange(len(x)) + .5) * .1, x, left=np.nan, right=np.nan)
c = lambda a, b: (lambda k: np.corrcoef(a[k], b[k])[0, 1])(np.isfinite(a) & np.isfinite(b))
log = {r: json.load(open(f"{D}/eeg/log/{r}.json"))["from_"] for r in RUNS}
if part == "a":
    S = np.arange(-4, 5); M = {}
    for r in RUNS:
        if task(r) != "checker": continue
        e, f = np.load(f"{D}/eeg/{r}.npz"), np.load(f"{D}/fmri/{r}.npz"); ch = [str(x) for x in e["channels"]]; x = e["eeg"][[ch.index(q) for q in ("O1", "Oz", "O2", "POz")]].astype(float) * 1e6; p = env(x, 11.5, 12.5) + env(x, 23.5, 24.5) - env(x, 9, 11) - env(x, 21, 23); p = np.convolve(p, np.ones(20) / 20, "same"); p = np.convolve(p - p.mean(), hrf)[:len(p)] * .1
        y = clean(f["roi"][:, [str(q) for q in f["roi_names"]].index("Occipital pole")].astype(float), f["motion"]); t = np.arange(len(y)) * 2.1 + 1.05; v = slice(8, len(y) - 4); M[r] = [c(at(p, t - s * 2.1)[v], y[v]) for s in S]
    A = np.array([M[r] for r in M]); print("a. checkerboard,", len(M), "runs. EEG moved later by s volumes: mean r", dict(zip(S.tolist(), np.round(np.nanmean(A, 0), 3).tolist())))
    for k, tag in ((0, "day 1"), (1, "day 2")): L = [r for r in M if who(r) in U["days"] and ses(r) == U["days"][who(r)][k]]; print("   ", tag, len(L), "runs", dict(zip(S.tolist(), np.round(np.mean([M[r] for r in L], 0), 3).tolist())))
    print("    runs with the grid from the gradients:", {r: [int(S[np.argmax(M[r])]), round(float(np.max(M[r])), 2)] for r in M if log[r] == "gradients"})
if part == "b":
    from multiprocessing import Pool
    lead = np.arange(-8, 20.1, .7); sig = ["Occipital pole", "Cuneus", "Thalamus", "Heschl’s gyrus", "global signal clean"]
    def one(r):
        e, f = np.load(f"{D}/eeg/{r}.npz"), np.load(f"{D}/fmri/{r}.npz"); ch = [str(x) for x in e["channels"]]; p = env(e["eeg"][[ch.index(q) for q in ("O1", "Oz", "O2", "POz", "PO3", "PO4", "PO7", "PO8")]].astype(float) * 1e6, 8, 12); p = np.convolve(p, np.ones(20) / 20, "same"); n = len(f["fd"]); t = np.arange(n) * 2.1 + 1.05; Y = clean(f["roi"][:, [[str(q) for q in f["roi_names"]].index(s) for s in sig]].astype(float)); v = slice(12, n - 5); p = clean(p[:, None])[:, 0]; return r, [[c(at(p, t - l)[v], Y[v, j]) for l in lead] for j in range(len(sig))]
    R = [r for r in RUNS if task(r) != "checker" and who(r) in U["days"]]
    with Pool(3) as pool: M = dict(pool.imap_unordered(one, R, chunksize=2))
    for grp, sel in (("rest", lambda r: task(r) == "rest"), ("other", lambda r: task(r) != "rest")):
        for k in (0, 1):
            L = [r for r in R if sel(r) and ses(r) == U["days"][who(r)][k]]; A = np.mean([np.mean([M[r] for r in L if who(r) == q], 0) for q in TESTED if any(who(r) == q for r in L)], 0)
            for j, s in enumerate(sig): i = int(np.argmax(np.abs(A[j]))); print(f"b. alpha to {s:20s} {grp:5s} day {k + 1}: strongest r {A[j, i]:+.3f} with the EEG {lead[i]:+.1f} s before the volume; course every 1.4 s from {lead[0]:.0f} s:", np.round(A[j, ::2], 2).tolist())
    np.savez("/data/rev/out/alpha_lag.npz", lead=lead, **{r: np.array(v) for r, v in M.items()})
if part == "c":
    N = np.load("/data/rev/nuis.npz"); S = np.arange(-8, 9); M = {}
    for r in RUNS:
        a, b = clean(N[f"hf|{r}"][1:][:, None])[:, 0], clean(np.log(N[f"fd|{r}"][1:] + .02)[:, None])[:, 0]; M[r] = [c(np.r_[np.full(max(s, 0), np.nan), a, np.full(max(-s, 0), np.nan)][max(-s, 0):][:len(b)] if s < 0 else np.r_[np.full(s, np.nan), a][:len(b)], b) for s in S]
    A = np.array([M[r] for r in RUNS]); print("c. EEG noise moved later by s volumes against displacement, median r", dict(zip(S.tolist(), np.round(np.median(A, 0), 3).tolist()))); G = [r for r in RUNS if log[r] == "gradients"]; print("   runs with the grid from the gradients:", {r: [int(S[np.argmax(M[r])]), round(float(np.max(M[r])), 2)] for r in G})
    P = {r: int(S[np.argmax(M[r])]) for r in RUNS}; strong = [r for r in RUNS if max(M[r]) > .35]; print("   runs with a clear peak (r > .35):", len(strong), "peak at", {int(s): sum(P[r] == s for r in strong) for s in S}, "| away from -1, 0, 1:", [(r, P[r], round(float(max(M[r])), 2)) for r in strong if abs(P[r]) > 1])
