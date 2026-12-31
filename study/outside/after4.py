"""After the lock, exploratory: what a good score in the four driven regions is made of.   python after4.py FITDIR OUT.json
For the four regions (mean of the four r) and the cuneus, plain and notch, each kind of EEG:
  another person's EEG of the same kind (people of the same fold, so the model has seen neither), and own minus another person's
  r between prediction and the stimulus course (flicker blocks convolved with the usual response), and the r that is left when the stimulus course is regressed out of prediction and truth
  the same with the mean fMRI course of the other people regressed out
  best shift of the prediction (volumes of 2.1 s)
  people one by one"""
import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
FOUR = ["Occipital pole", "Inferior occipital gyrus", "Calcarine cortex posterior", "Descending occipital gyrus"]; N = [np.load(f) for f in sorted(Path(sys.argv[1]).glob("N_f?.npz"))]; assert len(N) == 6; names = [str(n) for n in N[0]["names"]]; REG = {"four regions": [names.index(n) for n in FOUR], "cuneus": [S.seven(names)[0]]}
PP = {str(r): z["P"][i].astype(float) for z in N for i, r in enumerate(z["test"])}; T = {n: S.truth(n)[0] for n in S.CHK}; ppl = sorted({S.person(n) for n in S.CHK}); FOLD = {f"nat{k + 1:02d}": k % 6 for k in range(22)}; mo = {p: S.zs(np.mean([np.mean([T[n] for n in S.CHK if S.person(n) == q], 0) for q in ppl if q != p], 0)) for p in ppl}; o = {}
def out_of(x, c): c = S.zs(c); x = x - x.mean(0); return x - c * (x * c).mean(0)
f = lambda q: f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] p {q['p']:.4f} above {q['above']}/{q['n']}"
for reg, ix in REG.items():
    for v in ("", "n"):
        for k in ("out", "off", "on"):
            R = [r for r in sorted(PP) if S.kind(r) == k and S.version(r) == v]; Q = [(r, n) for r in R for n in S.truth_of(r)]; by = lambda h: S.by_person({(r, n): h(r, n) for r, n in Q}); g = lambda D: S.group(list(D.values())); w = o[f"{reg} | {'notch' if v else 'plain'} {k}"] = {}
            own = by(lambda r, n: S.corr(PP[r][:, ix], T[n][:, ix]).mean()); w["own EEG"] = g(own); oth = {p: np.mean([S.corr(PP[r][:, ix], T[n][:, ix]).mean() for n in T if S.person(n) == p for r in R if S.person(r) != p and FOLD[S.person(r)] == FOLD[p]]) for p in own}; w["another person's EEG"] = S.group(list(oth.values())); w["own minus another person's"] = S.group([own[p] - oth[p] for p in own])
            st = lambda r: np.repeat(S.stim(S.person(r))[:, None], len(ix), 1); w["prediction with the stimulus course"] = g(by(lambda r, n: S.corr(PP[r][:, ix], st(r)).mean())); w["stimulus course with the real fMRI"] = g(by(lambda r, n: S.corr(st(r), T[n][:, ix]).mean()))
            w["left when the stimulus course is regressed out of both"] = g(by(lambda r, n: S.corr(out_of(PP[r][:, ix], st(r)), out_of(T[n][:, ix], st(r))).mean())); w["left when the course of the other people is regressed out of both"] = g(by(lambda r, n: S.corr(out_of(PP[r][:, ix], mo[S.person(r)][:, ix]), out_of(T[n][:, ix], mo[S.person(r)][:, ix])).mean()))
            C = np.array([np.mean([S.corr(np.roll(PP[r][:, ix], s, 0), T[n][:, ix]).mean() for r, n in Q]) for s in range(-6, 7)]); w["best shift of the prediction, volumes"] = int(C.argmax()) - 6; w["people"] = {p: round(float(x), 3) for p, x in own.items()}
json.dump(o, open(sys.argv[2], "w"), indent=1)
for n, w in o.items(): print(n); [print("     ", m.ljust(68), f(x) if isinstance(x, dict) else x) for m, x in w.items() if m != "people"]
