"""After the lock, exploratory.   python after2.py FITDIR OUT.json
1 the plain alpha rule in the four regions that the flicker drives
2 does the model answer the flicker in the same way outside and inside, without any fMRI as truth: predicted map from one kind of EEG against the predicted map from another kind, and the predicted courses of the same person against each other
3 what the model adds to the course that all people share: people whose real cuneus rises in the flicker against people whose cuneus falls"""
import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
FOUR = ["Occipital pole", "Inferior occipital gyrus", "Calcarine cortex posterior", "Descending occipital gyrus"]; N = [np.load(f) for f in sorted(Path(sys.argv[1]).glob("N_f?.npz"))]; names = [str(n) for n in N[0]["names"]]; ix = [names.index(n) for n in FOUR]; cu = S.seven(names)[0]
PP = {str(r): z["P"][i] for z in N for i, r in enumerate(z["test"])}; Z = {str(r): z["size0"][i][:64] for z in N for i, r in enumerate(z["test"])}; RULE = np.load(S.OUT0 / "rule.npz"); T = {n: S.truth(n)[0] for n in S.CHK}; o = {}; g = S.group
pairs = lambda k, v="": [(r, n) for r in sorted(PP) if S.kind(r) == k and S.version(r) == v for n in S.truth_of(r)]
def per(f, P): return S.by_person({(r, n): f(r, n) for r, n in P})
rule4 = lambda r, n: np.r_[(lambda x: np.r_[x, x.mean()])(S.corr(np.repeat(RULE[f"alpha|{r}"][:, None], 4, 1), T[n][:, ix]))]
for k in ("out", "off", "on"): q = per(rule4, pairs(k)); o[f"alpha rule, {k}"] = {n: g([v[j] for v in q.values()]) for j, n in enumerate([*FOUR, "mean of four"])}
for v in ("", "n"):
    for k in ("out", "off", "on"): a, b = per(lambda r, n: S.corr(PP[r][:, ix], T[n][:, ix]).mean(), pairs(k, v)), per(lambda r, n: rule4(r, n)[-1], pairs(k)); o[f"{'notch' if v else 'plain'} model minus alpha rule, {k}, mean of four"] = g([a[p] - b[p] for p in a])
mp = {}; 
for r in PP: mp.setdefault((S.kind(r), S.version(r)), {}).setdefault(S.person(r), []).append(Z[r])
mp = {k: {p: np.mean(v, 0) for p, v in q.items()} for k, q in mp.items()}; rr = lambda x, y: float(np.corrcoef(x, y)[0, 1])
for v in ("", "n"):
    for a, b in (("out", "on"), ("out", "off"), ("off", "on")): A, B = mp[a, v], mp[b, v]; q = sorted(set(A) & set(B)); o[f"{'notch' if v else 'plain'} predicted map, {a} against {b}"] = dict(group=round(rr(np.mean([A[p] for p in q], 0), np.mean([B[p] for p in q], 0)), 3), own=g([rr(A[p], B[p]) for p in q]), other_person=g([np.mean([rr(A[p], B[x]) for x in q if x != p]) for p in q]))
    for a, b in (("out", "on"), ("out", "off"), ("off", "on")):
        R = [r for r in PP if S.kind(r) == a and S.version(r) == v]; tw = lambda r: r.replace(f"-{a}", f"-{b}"); own = {}; [own.setdefault(S.person(r), []).append(S.corr(PP[r], PP[tw(r)])) for r in R if tw(r) in PP]; own = {p: np.mean(x, 0) for p, x in own.items()}
        oth = {p: np.mean([S.corr(PP[r], PP[tw(x)]) for r in R if S.person(r) == p for x in R if S.person(x) != p and tw(x) in PP], 0) for p in own}; o[f"{'notch' if v else 'plain'} predicted course, {a} against {b}, same person and day"] = {n: dict(own=g([x[c] for x in own.values()]), another_person=g([x[c] for x in oth.values()]), difference=g([own[p][c] - oth[p][c] for p in own])) for n, c in (("cuneus", cu), ("Occipital pole", ix[0]), ("Lateral occipital cortex", names.index("Lateral occipital cortex")))}
sz = {p: np.mean([(T[n][:, cu] * S.stim(p)).mean() for n in S.CHK if S.person(n) == p]) for p in sorted({S.person(n) for n in S.CHK})}; sc = per(lambda r, n: S.corr(PP[r], T[n])[cu], pairs("out")); ps = per(lambda r, n: float(Z[r][cu]), pairs("out")); from scipy.stats import spearmanr
o["cuneus: people whose real signal falls in the flicker"] = dict(n=int(sum(v < 0 for v in sz.values())), r=g([sc[p] for p in sc if sz[p] < 0])); o["cuneus: people whose real signal rises"] = dict(n=int(sum(v > 0 for v in sz.values())), r=g([sc[p] for p in sc if sz[p] > 0]))
x = spearmanr([sz[p] for p in sc], [ps[p] for p in sc]); rng = np.random.default_rng(3); a, b = np.array([sz[p] for p in sc]), np.array([ps[p] for p in sc]); nu = [spearmanr(a, rng.permutation(b))[0] for _ in range(5000)]; o["cuneus: size of the real response against size of the predicted one over people"] = dict(rho=round(float(x[0]), 3), p_permutation=round(float((1 + (np.abs(nu) >= abs(x[0])).sum()) / 5001), 4), n=len(sc), predicted_falls=int((b < 0).sum()))
json.dump(o, open(sys.argv[2], "w"), indent=1)
f = lambda q: f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] p {q['p']:.4f} n {q['n']} above {q['above']}" if isinstance(q, dict) and "mean" in q and "lo" in q else ({k: f(v) for k, v in q.items()} if isinstance(q, dict) else q)
for n, q in o.items(): print(n, "|", f(q))
