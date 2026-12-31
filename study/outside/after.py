"""After the lock, exploratory: how severe is the shuffled-training null, and what the model predicts region by region.   python after.py FITDIR OUT.json
1 what a prediction must reach for p < .05 against the shuffled models, and the p that courses with a known link would get (stimulus course, mean fMRI of the other people, the person's own other day)
2 group map of the predicted response to the flicker, real and predicted, in the four regions that the flicker drives and in the cuneus
3 mean course over the cycle in the four regions, real and predicted from each kind of EEG"""
import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
FOUR = ["Occipital pole", "Inferior occipital gyrus", "Calcarine cortex posterior", "Descending occipital gyrus"]; D = Path(sys.argv[1]); L = [np.load(f) for f in sorted(D.glob("R_f?.npz"))]; N = [np.load(f) for f in sorted(D.glob("N_f?.npz"))]; assert len(L) == len(N) == 6
names = [str(n) for n in L[0]["names"]]; low = [n.lower() for n in names]; REG = {"cuneus": [S.seven(names)[0]], "four regions": [names.index(n) for n in FOUR]}
rec, run = [np.concatenate([z[k] for z in L]).astype(str) for k in ("pair_rec", "pair_run")]; R0, R = np.concatenate([z["r0"] for z in L]), np.concatenate([z["r"] for z in L], 1); n7 = np.concatenate([z["r"] for z in N], 1); assert np.allclose(R[:, :, S.seven(names)], n7, atol=2e-5), "the two null files do not agree"
T = {n: S.truth(n)[0] for n in S.CHK}; ppl = sorted({S.person(n) for n in S.CHK}); ST = {p: S.stim(p) for p in ppl}; o = {}
def agg(x, keep): P = {}; [P.setdefault(S.person(r), []).append(i) for i, r in enumerate(rec) if keep(r)]; return np.mean([x[:, v].mean(1) for v in P.values()], 0)
mean_others = {p: S.zs(np.mean([np.mean([T[n] for n in S.CHK if S.person(n) == q], 0) for q in ppl if q != p], 0)) for p in ppl}
for reg, ix in REG.items():
    q = o[reg] = {}; f = lambda x: x[..., ix].mean(-1)
    for v in ("", "n"):
        for k in ("out", "off", "on"):
            keep = lambda r: S.kind(r) == k and S.version(r) == v; nu, ob = agg(f(R)[..., None], keep)[:, 0], agg(f(R0)[None, :, None], keep)[0, 0]; a = np.abs(nu)
            q[("plain " if not v else "notch ") + k] = dict(r=round(float(ob), 4), p=round(float((1 + (a >= abs(ob)).sum()) / (1 + len(a))), 5), needed_for_p_05=round(float(np.quantile(a, .95)), 4), null_mean=round(float(nu.mean()), 4), null_sd=round(float(nu.std()), 4), share_of_null_above_zero=round(float((nu > 0).mean()), 3))
            if not v:
                pr = [(r, n) for r, n in zip(rec, run) if keep(r)]; ref = {"stimulus course": S.by_person({(r, n): f(S.corr(np.repeat(ST[S.person(r)][:, None], len(names), 1), T[n])) for r, n in pr}), "mean fMRI of the other people": S.by_person({(r, n): f(S.corr(mean_others[S.person(r)], T[n])) for r, n in pr})}
                for m, z in ref.items(): x = float(np.mean(list(z.values()))); q[f"{m}, scored like {k}"] = dict(r=round(x, 4), p=round(float((1 + (a >= abs(x)).sum()) / (1 + len(a))), 5))
    q["own fMRI of the other day"] = S.group(list(S.by_person({(a, b): f(S.corr(T[a], T[b])) for a in S.CHK for b in S.CHK if S.person(a) == S.person(b) and a < b}).values()))
RM = {n: (T[n][:, :64] * ST[S.person(n)][:, None]).mean(0) for n in S.CHK}; Z0 = {str(r): z["size0"][i][:64] for z in N for i, r in enumerate(z["test"])}; real = np.mean([np.mean([RM[n] for n in S.CHK if S.person(n) == p], 0) for p in ppl], 0); o["map"] = {}
for k in ("out", "off", "on"):
    for v in ("", "n"):
        P = {}; [P.setdefault(S.person(r), {}).setdefault(r, Z0[r]) for r, n in zip(rec, run) if S.kind(r) == k and S.version(r) == v]; M = np.array([np.mean(list(x.values()), 0) for x in P.values()]); m = M.mean(0); t = m / (M.std(0, ddof=1) / len(M) ** .5)
        o["map"][("plain " if not v else "notch ") + k] = dict(regions_predicted_to_fall=int((m < 0).sum()), four={n: [round(float(m[names.index(n)]), 3), round(float(t[names.index(n)]), 1)] for n in FOUR}, cuneus=[round(float(m[REG["cuneus"][0]]), 3), round(float(t[REG["cuneus"][0]]), 1)], lowest=[(names[i], round(float(m[i]), 3)) for i in np.argsort(m)[:6]], highest=[(names[i], round(float(m[i]), 3)) for i in np.argsort(-m)[:6]])
o["map"]["real"] = dict(four={n: round(float(real[names.index(n)]), 3) for n in FOUR}, cuneus=round(float(real[REG["cuneus"][0]]), 3), regions_that_fall=int((real < 0).sum()))
G = np.arange(0, 40, 1.); PP = {str(r): z["P"][i] for z in N for i, r in enumerate(z["test"])}; o["cycle"] = {}
for reg, ix in REG.items():
    cy = lambda y, p: np.mean([S.cycle(S.zs(y[:, i]), p) for i in ix], 0); C = {"real": S.by_person({(r, n): cy(T[n], S.person(r)) for r, n in zip(rec, run) if S.kind(r) == "out" and not S.version(r)})}
    for k in ("out", "off", "on"): C[k] = S.by_person({(r, n): cy(PP[r], S.person(r)) for r, n in zip(rec, run) if S.kind(r) == k and not S.version(r)}); C[k + ".n"] = S.by_person({(r, n): cy(PP[r], S.person(r)) for r, n in zip(rec, run) if S.kind(r) == k and S.version(r) == "n"})
    o["cycle"][reg] = {n: dict(mean=np.round(np.mean(list(x.values()), 0), 4).tolist(), se=np.round(np.std(list(x.values()), 0, ddof=1) / len(x) ** .5, 4).tolist(), n=len(x)) for n, x in C.items()}
json.dump(o, open(sys.argv[2], "w"), indent=1)
for reg in REG: print(reg); [print("   ", n.ljust(52), q) for n, q in o[reg].items()]
for n, q in o["map"].items(): print("map", n, q)
