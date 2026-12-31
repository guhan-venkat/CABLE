"""Is the gain from pupil and eye closure a response to the screen? NATVIEW, by kind of run (a reader's question).   python eye_by_task.py OUT.json DIR      run it from the folder of the model; DIR: predictions with the eye (cv*.npz, arm|run)"""
import os, re, sys; sys.path[:0] = [os.getcwd()]
from cablea import *
from scipy.stats import t as tdist
rng = np.random.default_rng(0); less = lambda x: (lambda z: z[:, :6] - z[:, 6:] * (z[:, :6] * z[:, 6:]).mean(0))(zs(np.asarray(x, float)))
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); s = np.concatenate([np.abs((rng.choice([-1., 1.], (10000, len(d))) * d).mean(1)) for _ in range(10)]); return dict(mean=round(float(d.mean()), 4), low=round(float(d.mean() - h), 4), high=round(float(d.mean() + h), 4), up=int((d > 0).sum()), n=len(d), p=float((1 + (s >= abs(d.mean()) - 1e-12).sum()) / 100001))
Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of("CV8:nat", ["cf2"])}; P = {}
for f in sorted(Path(sys.argv[2]).glob("cv*.npz")):
    z = np.load(f)
    for k in z.files:
        if "|" in k and "~" not in k: a, n = k.split("|"); P.setdefault(a, {})[n] = z[k].astype(float)
kind = lambda n: "rest" if re.search("rest", n) else "checkerboard" if "check" in n else "films"; who = lambda n: n.split(":")[1].split("-scan")[0]; res = {}; print({k: sum(kind(n) == k for n in P["eeg"]) for k in ("rest", "films", "checkerboard")}, sorted({n.split("-", 2)[-1] for n in P["eeg"]}))
for k in ("rest", "films", "checkerboard"):
    N = [n for n in P["eeg"] if kind(n) == k]; U = sorted({who(n) for n in N})
    for j, f in (("seven signals", lambda p, y: corr(p, y).mean()), ("regions", lambda p, y: corr(less(p), less(y)).mean())):
        v = {a: np.array([np.mean([f(P[a][n], Y[n]) for n in N if who(n) == u]) for u in U]) for a in P}; T = {"eye on top of EEG, heart, breathing": ci(v["eeg+heart+breath+eye"] - v["eeg+heart+breath"]), "eye on top of EEG": ci(v["eeg+eye"] - v["eeg"]), "EEG on top of heart, breathing, eye": ci(v["eeg+heart+breath+eye"] - v["heart+breath+eye"])}
        res[f"{k}|{j}"] = dict(people=len(U), runs=len(N), r={a: round(float(b.mean()), 4) for a, b in v.items()}, tests=T); print(f"{k}, {j}: {len(U)} people, {len(N)} runs | EEG {v['eeg'].mean():.3f} body {v['heart+breath+eye'].mean():.3f} eye {v['eye'].mean():.3f} all {v['eeg+heart+breath+eye'].mean():.3f} | " + " | ".join(f"{a} {t}" for a, t in T.items()))
json.dump(res, open(sys.argv[1], "w"))
