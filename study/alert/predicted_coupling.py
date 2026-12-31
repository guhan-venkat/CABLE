"""Does the model whose weights follow alertness carry the coupling of theta power with fMRI that a person shows?  PROTOCOL.md, part C, 'Mechanism'.
    python predicted_coupling.py nb|rest|sleep DIR OUT.json        DIR: predictions of model/cablea.py (keys ens|run with the alertness term, nostate|run without)
Coupling as in coupling.py, computed once with the measured signal and once with each prediction for a new person. Agreement: Pearson r over people between measured and predicted coupling, global signal; then the mean over the seven signals.
Difference between the two agreements: 95% bootstrap interval over people (10,000 draws)."""
import sys; from coupling import *
which, d, out = sys.argv[1:4]; P = {"ens": {}, "nostate": {}}
for f in sorted(Path(d).glob("*.npz")):
    z = np.load(f)
    for k in z.files:
        a = k.split("|")
        if a[0] in P: P[a[0]].setdefault(a[1], []).append(z[k].astype(float))
def key(s):                                                             # names in the prediction files: subXX-scanYY, sleep_subXX-scanYY
    if which == "nb": return s.name
    m = re.match(r"sub-(\d+)\|task-(\w+)_run-(\d+)", s.name); return ("sleep_" if which == "sleep" else "") + f"sub{int(m[1]):02d}-scan{int(m[3]):02d}"
scans = load(which) + (load(which, True) if which == "nb" else []); use = [s for s in scans if key(s) in P["ens"] and key(s) in P["nostate"]]; print(which, len(scans), "scans with features,", len(use), "with predictions; first names", [key(s) for s in scans[:2]], sorted(P["ens"])[:2])
U = sorted({s.person for s in use}); pm = lambda f: np.array([np.mean([f(s) for s in use if s.person == u], 0) for u in U]); pred = lambda k: lambda s: corr(s.theta, np.mean(P[k][key(s)], 0)[-len(s.vol):])
C = {"measured": pm(lambda s: corr(s.theta, s.Y)), "with alertness": pm(pred("ens")), "without": pm(pred("nostate"))}; r = lambda a, b: float(np.corrcoef(a, b)[0, 1]); g = 6; res = dict(set=which, people=U, signals=TARGETS, coupling={k: v.tolist() for k, v in C.items()})
def both(i): return [np.array([r(C["measured"][i, j], C[k][i, j]) for j in range(7)]) for k in ("with alertness", "without")]
a, b = both(np.arange(len(U))); B = np.array([[x[g] - y[g], (x - y).mean()] for x, y in (both(rng.integers(0, len(U), len(U))) for _ in range(10000))]); q = np.nanpercentile(B, [2.5, 97.5], 0)
res["agreement"] = {"global": dict(with_alertness=a[g], without=b[g], difference=[a[g] - b[g], *q[:, 0]]), "mean of seven": dict(with_alertness=a.mean(), without=b.mean(), difference=[(a - b).mean(), *q[:, 1]])}
print(len(U), "people | agreement of predicted with measured coupling over people, global signal: with alertness %.3f, without %.3f, difference %+.3f [%+.3f, %+.3f]" % (a[g], b[g], a[g] - b[g], *q[:, 0])); print("   mean of the seven signals: with %.3f, without %.3f, difference %+.3f [%+.3f, %+.3f]" % (a.mean(), b.mean(), (a - b).mean(), *q[:, 1])); print("   mean coupling, global signal: measured %+.3f, predicted with alertness %+.3f, without %+.3f" % tuple(C[k][:, g].mean() for k in C))
json.dump(res, open(out, "w"))
