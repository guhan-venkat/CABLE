"""Part I, scores.  python score_natview.py OUTDIR [eye] [OUT.json]      every arm of natview.py: r in new people (mean of 7 signals, runs averaged inside a person) and the locked differences with 95% interval and two-sided sign flip"""
import os, sys; sys.path[:0] = ["/data/code/model18"]
from cablea import *
from scipy.stats import t as tdist
D = Path(sys.argv[1]); eye = "eye" in sys.argv[2:]; js = [a for a in sys.argv[2:] if a.endswith(".json")]; Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs_of("CV8:nat", ["cf2"])}; P = {}
for f in sorted(D.glob("cv*.npz")):
    z = np.load(f)
    for k in z.files:
        if "|" in k: a, n = k.split("|"); P.setdefault(a, {})[n] = z[k]
N = sorted(P["eeg"]); who = lambda n: n.split(":")[1].split("-scan")[0]; U = sorted({who(n) for n in N}); r = {a: {n: corr(p[n], Y[n]) for n in N} for a, p in P.items()}; V = {a: np.array([np.mean([x[n] for n in N if who(n) == u], 0) for u in U]) for a, x in r.items()}; M = {a: v.mean(1) for a, v in V.items()}
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); g = np.random.default_rng(0); s = np.abs((g.choice([-1., 1.], (200000, len(d))) * d).mean(1)); return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}  p {(np.sum(s >= abs(d.mean()) - 1e-12) + 1) / 200001:.5f}"
print(len(N), "runs", len(U), "people"); S = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]
for a in M: print(f"{a:34s} {M[a].mean():.4f}  " + " ".join(f"{s} {v:.3f}" for s, v in zip(S, V[a].mean(0))))
T = [("I1 breathing on top of EEG and heart", "eeg+heart+breath", "eeg+heart"), ("breathing on top of EEG", "eeg+breath", "eeg"), ("heart on top of EEG", "eeg+heart", "eeg"), ("heart on top of EEG and breathing", "eeg+heart+breath", "eeg+breath"), ("EEG on top of heart and breathing", "eeg+heart+breath", "heart+breath"), ("I4 breathing of another person", "eeg+heart+breath~breath", "eeg+heart")]
if eye: T += [("I2 eye on top of EEG, heart, breathing", "eeg+heart+breath+eye", "eeg+heart+breath"), ("eye on top of EEG", "eeg+eye", "eeg"), ("I4 eye of another person", "eeg+heart+breath+eye~eye", "eeg+heart+breath"), ("I5 EEG on top of all three", "eeg+heart+breath+eye", "heart+breath+eye"), ("everything minus EEG", "eeg+heart+breath+eye", "eeg")]
for n, a, b in T: print(f"{n:42s} {M[b].mean():.4f} -> {M[a].mean():.4f}  {ci(M[a] - M[b])}")
if js: json.dump(dict(runs=len(N), people=U, r={a: v.tolist() for a, v in V.items()}), open(js[0], "w"))
