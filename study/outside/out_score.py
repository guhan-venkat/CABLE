"""All scores of PROTOCOL_outside.md.   python out_score.py RESTDIR ALLDIR|- OUT        (out_model.py fit + smooth and null.py of both arms, rule.py)
writes OUT/results.json, OUT/people.csv, OUT/cycle.csv, OUT/map.csv"""
import csv, json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
KIND = ("out", "off", "on"); DIRS = dict(rest=sys.argv[1], all=sys.argv[2]); OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True); FOLD = {f"nat{k + 1:02d}": k % 6 for k in range(22)}; res = {}; g = S.group
def load(d): return {k: v for f in sorted(Path(d).glob("f?.npz")) for k, v in np.load(f).items()}
FIT = {a: load(d) for a, d in DIRS.items() if d != "-"}; RULE = dict(np.load(S.OUT0 / "rule.npz")); TR7, TRA, NAMES = {}, {}, None
for run in S.CHK: y, NAMES = S.truth(run); TRA[run] = y; TR7[run] = y[:, S.seven(NAMES)]
i7 = S.seven(NAMES); ST = {p: S.stim(p) for p in FOLD}; RECS = sorted(k[4:] for k in FIT["rest"] if k.startswith("ens|")); m7 = lambda v: np.r_[v, np.mean(v)]          # seven signals, then their mean
def pairs(kind, ver=""): return [(r, run) for r in RECS if S.kind(r) == kind and S.version(r) == ver for run in S.truth_of(r)]
def scores(get, kind, ver=""): return {(r, run): m7(S.corr(get(r), TR7[run])) for r, run in pairs(kind, ver)}
def summary(D): P = S.by_person(D); return {n: g([v[j] for v in P.values()]) for j, n in enumerate([*S.ROIS7, "mean of seven"])}
def minus(A, B):
    """paired over people, only over (session, fMRI run) pairs that both sides have"""
    k = lambda D: {(S.person(r), S.session(r), run): v for (r, run), v in D.items()}; a, b = k(A), k(B); return summary({(f"{p}-scan{s}-x", run): a[p, s, run] - b[p, s, run] for p, s, run in a if (p, s, run) in b})
short = lambda q: {k: q[k] for k in ("cuneus", "mean of seven")}

# 1 predictions against the fMRI of another day: arms, versions, kinds
SC = {(a, v, k): scores(lambda r, a=a: FIT[a][f"ens|{r}"], k, v) for a in FIT for v in ("", "n", "f") for k in KIND}
res["scores"] = {f"{a}{'.' + v if v else ''} {k}": summary(q) for (a, v, k), q in SC.items()}; res["primary"] = res["scores"]["rest out"]["cuneus"]
res["pairs"] = {k: [len(SC["rest", "", k]), len(S.by_person(SC["rest", "", k]))] for k in KIND}
# 2 the three kinds of EEG against the same fMRI, and versions and arms against each other
D = dict(out_minus_on=("rest", "", "out", "rest", "", "on"), out_minus_off=("rest", "", "out", "rest", "", "off"), off_minus_on=("rest", "", "off", "rest", "", "on"))
if "all" in FIT: D |= dict(all_out_minus_on=("all", "", "out", "all", "", "on"), all_out_minus_off=("all", "", "out", "all", "", "off"), **{f"all_minus_rest_{k}": ("all", "", k, "rest", "", k) for k in KIND})
D |= {f"{n}_minus_plain_{k}": ("rest", v, k, "rest", "", k) for n, v in (("notch", "n"), ("fill", "f")) for k in KIND}; D |= {f"{n}_out_minus_on": ("rest", v, "out", "rest", v, "on") for n, v in (("notch", "n"), ("fill", "f"))}
res["differences"] = {n: short(minus(SC[q[:3]], SC[q[3:]])) for n, q in D.items()}
# 3 references: fMRI of one day against another day, the stimulus course, the mean course of the other people, inside EEG with its own fMRI, the plain rule
res["ceiling"] = summary({(a, b): m7(S.corr(TR7[a], TR7[b])) for a in S.CHK for b in S.CHK if S.person(a) == S.person(b) and a < b})
OT = {(r, run) for k in ("out",) for r, run in pairs(k)}
mean_of_others = {p: S.zs(np.mean([np.mean([TR7[n] for n in S.CHK if S.person(n) == q], 0) for q in sorted({S.person(n) for n in S.CHK}) if q != p], 0)) for p in FOLD}
res["stimulus course"] = summary({(r, run): m7(S.corr(np.repeat(ST[S.person(r)][:, None], 7, 1), TR7[run])) for r, run in OT}); res["other people's fMRI"] = summary({(r, run): m7(S.corr(mean_of_others[S.person(r)], TR7[run])) for r, run in OT})
own = lambda r: f"{S.person(r)}-scan{S.session(r)}-checker"; res["inside EEG with its own fMRI"] = summary({(r, own(r)): m7(S.corr(FIT["rest"][f"ens|{r}"], TR7[own(r)])) for r in RECS if S.kind(r) == "on" and not S.version(r) and own(r) in S.CHK})
RU = {k: {(r, run): np.repeat(S.corr(RULE[f"alpha|{r}"], TR7[run][:, 0]), 8) for r, run in pairs(k)} for k in KIND}; res["alpha rule, cuneus"] = {k: summary(RU[k])["cuneus"] for k in KIND}; res["model minus alpha rule, cuneus"] = {k: minus(SC["rest", "", k], RU[k])["cuneus"] for k in KIND}
# 4 another left-out person's outside EEG (same fold, so the model has seen neither), and turned predictions
def others(a, ver=""):
    o = {}
    for p in FOLD:
        mine = [run for run in S.CHK if S.person(run) == p]; q = [r for r in RECS if S.kind(r) == "out" and S.version(r) == ver and S.person(r) != p and FOLD[S.person(r)] == FOLD[p]]
        if mine and q: o[p] = np.mean([m7(S.corr(FIT[a][f"ens|{r}"], TR7[run])) for r in q for run in mine], 0)
    return o
for a in FIT:
    O, P = others(a), S.by_person(SC[a, "", "out"]); res[f"another person's outside EEG, {a}"] = {n: g([O[p][j] for p in P if p in O]) for n, j in (("cuneus", 0), ("mean of seven", 7))}; res[f"own minus another person's, {a}"] = {n: g([P[p][j] - O[p][j] for p in P if p in O]) for n, j in (("cuneus", 0), ("mean of seven", 7))}
def turned(kind, ver="", a="rest"):
    B = S.by_person({(r, run): np.array([S.corr(np.roll(FIT[a][f"ens|{r}"][:, 0], s), TR7[run][:, 0]) for s in range(86)]) for r, run in pairs(kind, ver)}); M = np.array(list(B.values())); rng = np.random.default_rng(1); x = np.array([M[np.arange(len(M)), rng.integers(0, 86, len(M))].mean() for _ in range(20000)]); c = M.mean(0); near = np.r_[c[-9:], c[:10]]
    return dict(p=round(float((1 + (np.abs(x) >= abs(c[0])).sum()) / 20001), 5), best_shift_volumes=int(near.argmax()) - 9, r_best=round(float(near.max()), 4), r_0=round(float(c[0]), 4), curve=[round(float(v), 4) for v in near])
res["turned predictions, cuneus"] = {k: turned(k) for k in KIND}; res["turned predictions, cuneus, notch"] = {k: turned(k, "n") for k in KIND}
# 5 shuffled training: how often does a model with a broken EEG-fMRI link do as well
N = {a: [np.load(f) for f in sorted(Path(d).glob("N_f?.npz"))] for a, d in DIRS.items() if d != "-"}; N = {a: v for a, v in N.items() if v}; res["shuffled training"] = {}; res["check smoother"] = {}
def agg(rec, run, X, keep):
    """X: shuffles x pairs x k -> shuffles x k, mean over the people of the means over their pairs"""
    ppl = {}
    for i, (r, n) in enumerate(zip(rec, run)):
        if keep(r): ppl.setdefault(S.person(r), []).append(i)
    return np.mean([X[:, v].mean(1) for v in ppl.values()], 0)
for a, L in N.items():
    rec, run = [np.concatenate([z[k] for z in L]) for k in ("pair_rec", "pair_run")]; R0, R = np.concatenate([z["r0"] for z in L]), np.concatenate([z["r"] for z in L], 1); P7 = {str(r): z["P"][i][:, i7] for z in L for i, r in enumerate(z["test"])}
    res["check smoother"][a] = dict(largest_difference=float(max(np.abs(P7[r] - FIT[a][f"ens|{r}"]).max() for r in P7)), sd_of_predictions=float(np.mean([P7[r].std(0).mean() for r in P7])))
    for v in ("", "n"):
        for k in KIND:
            keep = lambda r: S.kind(r) == k and S.version(r) == v; o, x = agg(rec, run, R0[None], keep)[0], agg(rec, run, R, keep); o, x = np.r_[o, o.mean()], np.c_[x, x.mean(1)]
            res["shuffled training"][f"{a}{'.' + v if v else ''} {k}"] = {n: dict(r=round(float(o[j]), 4), null_mean=round(float(x[:, j].mean()), 4), null_sd=round(float(x[:, j].std()), 4), p=round(float((1 + (np.abs(x[:, j]) >= abs(o[j])).sum()) / (1 + len(x))), 5), shuffles=len(x)) for n, j in (("cuneus", 0), ("mean of seven", 7))}
# 6 mean response over the cycle, cuneus
G = np.arange(0, 40, 1.); C = {"real": S.by_person({(r, run): S.cycle(TR7[run][:, 0], S.person(r)) for r, run in OT})}
C["real, people of on"] = S.by_person({(r, run): S.cycle(TR7[run][:, 0], S.person(r)) for r, run in pairs("on")})
for k in KIND:
    for v in ("", "n"): C[f"{k}{'.' + v if v else ''}"] = S.by_person({(r, run): S.cycle(S.zs(FIT["rest"][f"ens|{r}"][:, 0]), S.person(r)) for r, run in pairs(k, v)})
    if "all" in FIT: C[f"{k} all"] = S.by_person({(r, run): S.cycle(S.zs(FIT["all"][f"ens|{r}"][:, 0]), S.person(r)) for r, run in pairs(k)})
    C[f"{k} rule"] = S.by_person({(r, run): S.cycle(RULE[f"alpha|{r}"], S.person(r)) for r, run in pairs(k)})
with open(OUT / "cycle.csv", "w") as f:
    w = csv.writer(f); w.writerow(["course", "second", "mean", "se", "people"])
    for n, P in C.items(): M = np.array(list(P.values())); [w.writerow([n, int(s), round(float(m), 4), round(float(e), 4), len(M)]) for s, m, e in zip(G, M.mean(0), M.std(0, ddof=1) / np.sqrt(len(M)))]
real = np.mean(list(C["real"].values()), 0); res["cycle, group means against the real one, r over 40 points"] = {n: round(float(np.corrcoef(real, np.mean(list(P.values()), 0))[0, 1]), 3) for n, P in C.items() if n != "real"}
size = lambda c: float(c[26:].mean() - c[6:22].mean()); res["cycle size: 26 to 39 s minus 6 to 21 s, SD units"] = {n: g([size(c) for c in P.values()]) for n, P in C.items()}
# 7 map: size of the response to the stimulus in the 64 regions
def rr(x, y): return float(np.corrcoef(x, y)[0, 1])
RM = {run: (TRA[run][:, :64] * ST[S.person(run)][:, None]).mean(0) for run in S.CHK}; res["map"] = {}; rows = {"region": NAMES[:64]}
for a, L in N.items():
    Z0 = {str(r): z["size0"][i][:64] for z in L for i, r in enumerate(z["test"])}; ZS = {str(r): z["size"][:, i, :64] for z in L for i, r in enumerate(z["test"])}; PP = {str(r): z["P"][i][:, :64] for z in L for i, r in enumerate(z["test"])}
    for v in ("", "n"):
        for k in KIND:
            Q = pairs(k, v); ppl = sorted({S.person(r) for r, _ in Q}); rm = {p: np.mean([RM[run] for r, run in Q if S.person(r) == p], 0) for p in ppl}; pm = {p: np.mean([Z0[r] for r, _ in Q if S.person(r) == p], 0) for p in ppl}; real_, pred_ = np.mean(list(rm.values()), 0), np.mean(list(pm.values()), 0); ob = rr(real_, pred_); each = [rr(rm[p], pm[p]) for p in ppl]
            sh = {p: np.mean([ZS[r] for r, _ in Q if S.person(r) == p], 0) for p in ppl}; ns = len(next(iter(sh.values()))); nm = np.mean(list(sh.values()), 0); ng = np.array([rr(real_, x) for x in nm]); ne = np.array([np.mean([rr(rm[p], sh[p][s]) for p in ppl]) for s in range(ns)])
            tz = {r: np.stack([((lambda y: y - y.mean(0))(np.roll(PP[r], s, 0)) * ST[S.person(r)][:, None]).mean(0) for s in range(19)]) for r in {r for r, _ in Q}}; rng = np.random.default_rng(2); tg = np.array([rr(real_, np.mean([np.mean([tz[r][s] for r, _ in Q if S.person(r) == p], 0) for p, s in zip(ppl, rng.integers(0, 19, len(ppl)))], 0)) for _ in range(2000)])
            n = f"{a}{'.' + v if v else ''} {k}"; res["map"][n] = dict(r_group_mean=round(ob, 3), p_shuffled_training=round(float((1 + (np.abs(ng) >= abs(ob)).sum()) / (1 + ns)), 5), null_sd=round(float(ng.std()), 3), p_turned_course=round(float((1 + (tg >= ob).sum()) / 2001), 5), person_by_person=g(each), p_shuffled_person=round(float((1 + (np.abs(ne) >= abs(np.mean(each))).sum()) / (1 + ns)), 5), regions_with_same_sign=int((np.sign(real_) == np.sign(pred_)).sum()))
            if v == "": rows[f"predicted {n}"] = np.round(pred_, 4); rows.setdefault("real", np.round(real_, 4))
two = [(a, b) for a in S.CHK for b in S.CHK if S.person(a) == S.person(b) and a < b]; res["map ceiling"] = dict(day_against_day=g(list(S.by_person({(a, b): rr(RM[a], RM[b]) for a, b in two}).values())), person_against_mean_of_others=g([rr(np.mean([RM[n] for n in S.CHK if S.person(n) == p], 0), np.mean([RM[n] for n in S.CHK if S.person(n) != p], 0)) for p in sorted({S.person(n) for n in S.CHK})]))
with open(OUT / "map.csv", "w") as f: w = csv.writer(f); w.writerow(rows); w.writerows(zip(*rows.values()))
# 8 person by person
with open(OUT / "people.csv", "w") as f:
    w = csv.writer(f); cols = {f"{a}{'.' + v if v else ''} {k}": S.by_person(q) for (a, v, k), q in SC.items()}; ce = S.by_person({(a, b): m7(S.corr(TR7[a], TR7[b])) for a, b in two}); sc = S.by_person({(r, run): m7(S.corr(np.repeat(ST[S.person(r)][:, None], 7, 1), TR7[run])) for r, run in OT}); ru = {k: S.by_person(RU[k]) for k in KIND}; w.writerow(["person", "fMRI runs", *[f"cuneus {c}" for c in cols], *[f"mean7 {c}" for c in cols], "cuneus day against day", "cuneus stimulus course", *[f"alpha rule {k}" for k in KIND]])
    for p in sorted(cols["rest out"]): f3 = lambda D, j: round(float(D[p][j]), 3) if p in D else ""; w.writerow([p, sum(S.person(n) == p for n in S.CHK), *[f3(c, 0) for c in cols.values()], *[f3(c, 7) for c in cols.values()], f3(ce, 0), f3(sc, 0), *[f3(ru[k], 0) for k in KIND]])
json.dump(res, open(OUT / "results.json", "w"), indent=1); print("DONE score")
