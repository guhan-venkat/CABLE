"""Reviewer's recount. Own code: nothing imported from the reviewed folder. Reads the 72 member files, averages the members itself, scores against Ynb[12:].
usage: python recount.py CALDIR OUT.json"""
import sys, json, re, glob, itertools, os
import numpy as np
CAL, OUT = sys.argv[1:3]
members = [f"m{i:02d}" for i in range(1, 13)]
used = json.load(open("/data/code2/jne/twoday/runs_used.json"))
P = {}                                            # arm -> run -> list of member predictions
for f in sorted(glob.glob(CAL + "/parts/*.npz")):
    fold, m = re.match(r".*/(nat\d)__(m\d\d)\.npz$", f).groups()
    z = np.load(f)
    for k in z.files:
        arm, run = k.split("|"); P.setdefault(arm, {}).setdefault(run, {})[m] = z[k].astype(np.float64)
print("arms", {a: len(v) for a, v in P.items()})
assert all(sorted(v) == members for a in P for v in P[a].values())
Y = {r: np.load(f"/data/nat/cache3/{r}.npz")["Ynb"].astype(np.float64)[12:] for r in P["pop"]}
def pearson(a, b):
    a = a - a.mean(0); b = b - b.mean(0); return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
E = {a: {r: np.mean([v[m] for m in members], 0) for r, v in P[a].items()} for a in P}
R = {a: {r: pearson(E[a][r], Y[r]) for r in E[a]} for a in E}            # run x 7
pers = lambda r: r.split("-scan")[0]; sess = lambda r: int(r.split("-scan")[1][0])
people = sorted(used["days"])
def signflip(d):
    d = np.asarray(d); n = len(d); S = np.array(list(itertools.product([1, -1], repeat=n)), float); return float((np.abs(S @ d) >= abs(d.sum()) - 1e-12).mean())
from scipy.stats import t as T, wilcoxon, ttest_1samp
def table(a, b, day, R=R, sel=lambda r: True):
    d = {}
    for q in people:
        days = [day] if day is not None else [0, 1]; v = []
        for k in days:
            L = [r for r in R[a] if pers(r) == q and sess(r) == used["days"][q][k] and r in R[b] and sel(r)]
            if L: v.append((np.mean([R[a][r].mean() for r in L]), np.mean([R[b][r].mean() for r in L]), len(L)))
        if v: d[q] = (np.mean([x[0] for x in v]), np.mean([x[1] for x in v]), sum(x[2] for x in v))
    x = np.array([d[q][0] - d[q][1] for q in d]); h = T.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(people=len(x), runs=int(sum(v[2] for v in d.values())), a=float(np.mean([v[0] for v in d.values()])), b=float(np.mean([v[1] for v in d.values()])), diff=float(x.mean()), ci=[float(x.mean() - h), float(x.mean() + h)], p_flip=signflip(x), p_t=float(ttest_1samp(x, 0).pvalue), p_wilcoxon=float(wilcoxon(x).pvalue), better=int((x > 0).sum()), median=float(np.median(x)), each={q: round(float(v[0] - v[1]), 4) for q, v in d.items()})
o = {}
for day, tag in ((1, "day2"), (0, "day1"), (None, "both")):
    for a, b in (("day", "pop"), ("daylen", "pop"), ("sham", "pop"), ("day", "sham"), ("shift", "pop"), ("own", "pop"), ("same", "pop"), ("daym", "pop"), ("same", "daym"), ("day5", "pop"), ("day10", "pop"), ("day20", "pop")):
        v = table(a, b, day); o[f"{tag} {a}-{b}"] = v
        print(f"{tag:5s} {a:7s}-{b:5s} n {v['people']:2d} runs {v['runs']:3d}  {v['a']:.4f} vs {v['b']:.4f}  {v['diff']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]  flip p {v['p_flip']:.5f}  t p {v['p_t']:.5f}  wilcoxon {v['p_wilcoxon']:.5f}  better {v['better']}  median {v['median']:+.4f}")
# single members, single folds, single signals
print("\nday-pop, day 2, member by member (each member alone):")
for m in members:
    Rm = {a: {r: pearson(P[a][r][m], Y[r]) for r in P[a]} for a in ("day", "pop", "sham")}; v = table("day", "pop", 1, Rm); w = table("day", "sham", 1, Rm); print(f"  {m} pop {v['b']:.4f} day {v['a']:.4f} diff {v['diff']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] p {v['p_flip']:.4f} better {v['better']} | day-sham {w['diff']:+.4f} p {w['p_flip']:.4f}"); o[f"member {m}"] = v
print("\nday-pop, day 2, runs pooled without person averaging:", float(np.mean([R["day"][r].mean() - R["pop"][r].mean() for r in R["day"] if sess(r) == used["days"][pers(r)][1]])), "share of runs better", float(np.mean([R["day"][r].mean() > R["pop"][r].mean() for r in R["day"] if sess(r) == used["days"][pers(r)][1]])))
print("each person day 2", o["day2 day-pop"]["each"])
json.dump(o, open(OUT, "w"), indent=1)
np.savez("/data/rev/ens_and_targets.npz", **{f"{a}|{r}": E[a][r] for a in E for r in E[a]}, **{f"target|{r}": Y[r] for r in Y})
