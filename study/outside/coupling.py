"""After the lock, exploratory: does the sign of the link between EEG power and the visual cortex differ between the training runs (rest, films) and the flicker?   python coupling.py OUT.json
Inside EEG with its own simultaneous fMRI, all usable runs of the two-day work. Power below 7 Hz, 7 to 15 Hz and above 15 Hz (mean over 26 channels, standardised) convolved with the usual response, r with the real signal over volumes 12 on.
Runs averaged inside a person, then people. No model is involved."""
import json, sys; sys.dont_write_bytecode = True
import numpy as np
import scoring as S
B = {"below 7 Hz": [0, 1, 2], "7 to 15 Hz": [3, 4, 5, 6], "above 15 Hz": list(range(7, 22))}; FOUR = ("Occipital pole", "Inferior occipital gyrus", "Calcarine cortex posterior", "Descending occipital gyrus"); R = {}; h = S.hrf(.1)
kind = lambda n: "checkerboard" if n.endswith("-checker") else ("rest" if "-rest" in n else "films")
for n in sorted(S.USED):
    z = np.load(S.NAT / f"cache3/{n}.npz"); x = z["v26_cf2"]; nb = len(x); x = x.reshape(nb, 26, 22); ok = z["valid"]; y, names = S.fmri(n); tb = (np.arange(nb) + .5) * .8; v = (np.arange(len(y)) + S.FIRST) * S.TR; t = np.arange(0, v[-1] + .1, .1)
    if ok.mean() < .5: continue
    c = [names.index(q) for q in FOUR] + [S.seven(names)[0]]; o = []
    for b in B.values(): w = x[:, :, b]; w = ((w - w[ok].mean(0)) / (w[ok].std(0) + 1e-9)).mean((1, 2)); q = np.interp(t, tb[ok], w[ok]); q = np.convolve(q - q.mean(), h)[:len(t)]; r = S.corr(np.repeat(np.interp(v, t, q)[:, None], len(c), 1), y[:, c]); o.append(np.r_[r[:4].mean(), r[4], r[0]])
    R.setdefault(kind(n), {}).setdefault(S.person(n), []).append(o)
out = {}; f = lambda q: f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] p {q['p']:.4f} above {q['above']}/{q['n']}"
for k, P in R.items():
    P = {p: np.mean(v, 0) for p, v in P.items()}; print(k, "runs", sum(len(v) for v in R[k].values()), "people", len(P))
    for i, b in enumerate(B):
        for j, reg in enumerate(("four regions", "cuneus", "occipital pole")): out[f"{k} | {b} | {reg}"] = S.group([v[i, j] for v in P.values()])
        print("    ", b.ljust(12), {reg: f(out[f"{k} | {b} | {reg}"]) for reg in ("four regions", "cuneus")})
A, C = ({p: np.mean(v, 0) for p, v in R[k].items()} for k in ("rest", "checkerboard")); F = {p: np.mean(v, 0) for p, v in R["films"].items()}
for i, b in enumerate(B): out[f"checkerboard minus rest | {b} | four regions"] = S.group([C[p][i, 0] - A[p][i, 0] for p in C if p in A]); out[f"checkerboard minus films | {b} | four regions"] = S.group([C[p][i, 0] - F[p][i, 0] for p in C if p in F]); print("checkerboard minus rest", b, f(out[f"checkerboard minus rest | {b} | four regions"]), "| minus films", f(out[f"checkerboard minus films | {b} | four regions"]))
json.dump(out, open(sys.argv[1], "w"), indent=1)
