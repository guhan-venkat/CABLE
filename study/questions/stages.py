"""Part P, question 3: is the prediction only drowsiness?  ds003768, sleep stages scored by hand every 30 s by the authors of the data set.
    python stages.py OUT.json STAGES rest=DIR sleep=DIR [NAME=net:DIR|fair:DIR:MODEL|une:DIR ...]      run it from the folder of the model (EVIDENCE of ds003768); DIR: output of cablea.py; further models for the rest runs only
A volume belongs to the stage of the epoch 5.6 s before it, as in ../alert/coupling.py. r inside the volumes of one stage of a scan (at least 60), mean of 7 signals, scans averaged inside a person. `regions`: the same for the six regions without the global signal."""
import glob, os, re, sys; sys.path[:0] = [os.getcwd()]
from versus import *
ALL = {}; rng = np.random.default_rng(0); less = lambda x: (lambda z: z[:, :6] - z[:, 6:] * (z[:, :6] * z[:, 6:]).mean(0))(zs(np.asarray(x, float)))
def ci(d): d = np.asarray(d, float); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); s = np.abs((rng.choice([-1., 1.], (100000, len(d))) * d).mean(1)); return dict(mean=round(float(d.mean()), 4), low=round(float(d.mean() - h), 4), high=round(float(d.mean() + h), 4), up=int((d > 0).sum()), n=len(d), p=float((1 + (s >= abs(d.mean()) - 1e-12).sum()) / 100001))
out, stages = sys.argv[1:3]; A = dict(a.split("=", 1) for a in sys.argv[3:]); lab = {}
for p in glob.glob(f"{stages}/*.tsv"):
    for l in open(p).read().splitlines()[1:]: a = re.fullmatch(r"(?:\d+\s+)?(task-\S+)\s+(\d+)\s+(.+?)\s*", l); lab[Path(p).stem[:6], a[1], int(a[2])] = a[3]
def stage(n, N, kind): s, k = re.match(r"(?:sleep_)?sub-?(\d+)-(?:scan|run)(\d+)", n).groups(); return np.array([lab.get((f"sub-{int(s):02d}", f"task-{kind}_run-{int(k)}", int((v * 2.1 - 5.6) // 30) * 30), "") for v in range(FIRST, FIRST + N)])
res = {}
for kind, set_ in (("rest", "C3"), ("sleep", "C3sleep")):
    if kind not in A: continue
    Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}; M = {"CABLE": read("cable:" + A[kind], Y)}
    if kind == "rest": M.update({k: read(v, Y) for k, v in A.items() if k not in ("rest", "sleep")})
    ids = sorted(set.intersection(*[set(m) for m in M.values()])); S = {n: stage(n, len(Y[n]), kind) for _, n in ids}; print(kind, len(ids), "scans; share of volumes", {k: round(float(np.mean([np.mean(x == k) for x in S.values()])), 3) for k in ("W", "1", "2", "3", "")}); R = {}
    for k in ("W", "1", "2", "3", "asleep", "all"):
        for name, m in M.items():
            for s, n in ids:
                q = S[n] == k if k in ("W", "1", "2", "3") else np.isin(S[n], ["1", "2", "3"]) if k == "asleep" else np.ones(len(S[n]), bool)
                if q.sum() >= 60: R.setdefault(k, {}).setdefault(name, {}).setdefault(person(n), []).append((corr(m[s, n][q], Y[n][q]).mean(), corr(less(m[s, n][q]), less(Y[n][q])).mean()))
    T = {}
    for k, d in R.items():
        U = sorted(d["CABLE"]); v = {a: np.array([np.mean(b[u], 0) for u in U]) for a, b in d.items()}; T[k] = dict(people=U, r={a: b[:, 0].round(5).tolist() for a, b in v.items()}, regions={a: b[:, 1].round(5).tolist() for a, b in v.items()})
        print(f"  {k:7s} {len(U)} people | " + " | ".join(f"{a} {b[:, 0].mean():.3f} (regions {b[:, 1].mean():.3f})" for a, b in v.items()) + " | CABLE " + str(ci(v["CABLE"][:, 0])) + "".join(f" | minus {a} {ci(v['CABLE'][:, 0] - b[:, 0])}" for a, b in v.items() if a != "CABLE"))
    for a, b in (("W", "1"), ("W", "2"), ("W", "asleep")):
        if a in T and b in T: U = sorted(set(T[a]["people"]) & set(T[b]["people"])); f = lambda x: np.array([T[x]["r"]["CABLE"][T[x]["people"].index(u)] for u in U]); T[f"{b} minus {a}"] = ci(f(b) - f(a)) if len(U) > 3 else None; print(f"  same people, {b} minus {a}:", T[f"{b} minus {a}"], round(float(f(a).mean()), 3), round(float(f(b).mean()), 3))
    # between people: accuracy against the share of time asleep, the number of changes of stage and the size of the global signal
    U = sorted({person(n) for _, n in ids}); by = lambda f: np.array([np.mean([f(n) for _, n in ids if person(n) == u]) for u in U]); acc = np.array([np.mean([corr(M["CABLE"][s, n], Y[n]).mean() for s, n in ids if person(n) == u]) for u in U]); X = {"share asleep": by(lambda n: np.isin(S[n], ["1", "2", "3"]).mean()), "changes of stage": by(lambda n: (S[n][1:] != S[n][:-1]).mean() * len(S[n])), "share of the regions' variance in the global signal": by(lambda n: ((zs(Y[n])[:, :6] * zs(Y[n])[:, 6:]).mean(0) ** 2).mean()), "size of the global signal": by(lambda n: Y[n][:, 6].std())}
    from scipy.stats import spearmanr
    for k, x in X.items():
        r, p = spearmanr(x, acc); b = [spearmanr(x[i], acc[i])[0] for i in rng.integers(0, len(U), (4000, len(U)))]; T[k] = dict(rho=round(float(r), 3), p=float(p), low=round(float(np.nanpercentile(b, 2.5)), 3), high=round(float(np.nanpercentile(b, 97.5)), 3), n=len(U)); print(f"  over {len(U)} people, accuracy against {k}: rho {T[k]}")
    res[kind] = T
json.dump(res, open(out, "w"))
