"""After the lock, exploratory: what the slow rhythms do over the cycle.   python slow.py OUT.json
Power below 7 Hz (bands 0 to 2 of the fine spectrum, mean over the 26 channels, each channel and band standardised over the recording) over the cycle, for the three kinds of EEG.
Then the simplest rule made of it: this power convolved with the usual response, sign as it is, against the real cuneus signal of another day; and the same for 7 to 15 Hz and above 15 Hz."""
import json, sys; sys.dont_write_bytecode = True
import numpy as np
import scoring as S
D = S.OUT0; B = {"below 7 Hz": [0, 1, 2], "7 to 15 Hz": [3, 4, 5, 6], "above 15 Hz": list(range(7, 22))}; T = {}; o = {}; NAMES = None
for n in S.CHK: T[n], NAMES = S.truth(n)
cu = S.seven(NAMES)[0]; four = [NAMES.index(n) for n in ("Occipital pole", "Inferior occipital gyrus", "Calcarine cortex posterior", "Descending occipital gyrus")]; G = np.arange(0, 40, 1.); tb = (np.arange(257) + .5) * .8
def course(rec, b):
    z = np.load(D / f"cache3/{rec}.npz"); x = z["v26_cf2"].reshape(257, 26, 22)[:, :, B[b]]; ok = z["valid"]; x = (x - x[ok].mean(0)) / x[ok].std(0); x = x.mean((1, 2)); return np.interp(tb, tb[ok], x[ok])
def rule(x): h = S.hrf(.1); t = np.arange(0, S.NV * S.TR, .1); y = np.convolve(np.interp(t, tb, x - x.mean()), h)[:len(t)]; return np.interp(S.V * S.TR, t, y)
f = lambda q: f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] p {q['p']:.4f} above {q['above']}/{q['n']}"
for k in ("out", "off", "on"):
    R = [r.stem for r in sorted((D / "cache3").glob(f"nat*-{k}.npz")) if S.truth_of(r.stem)]
    for b in B:
        X = {r: course(r, b) for r in R}; cyc = {}
        for r in R: t = tb - S.OFFSET(S.person(r)); cyc.setdefault(S.person(r), []).append(np.mean([np.interp(c * 40 + G, t, X[r]) for c in range(1, 5)], 0))
        M = np.array([np.mean(v, 0) for v in cyc.values()]); o[f"{k} | {b} | cycle"] = dict(mean=M.mean(0).round(4).tolist(), se=(M.std(0, ddof=1) / len(M) ** .5).round(4).tolist(), n=len(M))
        sc = S.by_person({(r, n): np.r_[S.corr(rule(X[r]), T[n][:, cu]), np.mean([S.corr(rule(X[r]), T[n][:, c]) for c in four])] for r in R for n in S.truth_of(r)}); o[f"{k} | {b} | rule against real cuneus"] = S.group([v[0] for v in sc.values()]); o[f"{k} | {b} | rule against the four regions"] = S.group([v[1] for v in sc.values()])
        print(k.ljust(4), b.ljust(12), "rule against cuneus", f(S.group([v[0] for v in sc.values()])), "| four regions", f(S.group([v[1] for v in sc.values()]))); print("      cycle, every 2 s from the end of the flicker:", M.mean(0)[::2].round(2))
json.dump(o, open(sys.argv[1], "w"), indent=1)
