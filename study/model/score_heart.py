"""CABLE with the heart against the same CABLE without it, person by person.
    python score_heart.py OUT.json SET:KEY:WITHOUT_DIR:WITH_DIR[:held|dev] ...      KEY ens or nostate (g = 0); SET may hold colons itself, so write it with '~' in their place (ZS~nb+rest>ucl)
    python score_heart.py pool FILE.json ...                                        one sign-flip test over the people of several files
r per scan and signal, mean of 7, scans averaged inside a person."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from cablea import *
from scipy.stats import t as tdist
rng = np.random.default_rng(0)
def ci(v): v = np.asarray(v, float); h = tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return f"{v.mean():+.4f} [{v.mean()-h:+.4f}, {v.mean()+h:+.4f}] {int((v>0).sum())}/{len(v)}"
def flip(d, n=100000): d = np.asarray(d, float); s = np.concatenate([(rng.choice([-1., 1.], (5000, len(d))) * d).mean(1) for _ in range(n // 5000)]); return (1 + (np.abs(s) >= abs(d.mean()) - 1e-12).sum()) / (n + 1)
if sys.argv[1] == "pool":
    D = [(f, json.load(open(f))) for f in sys.argv[2:]]; d = [b - a for _, x in D for k in x.values() for a, b in k["people"].values()]
    for f, x in D: [print(f"  {s:28s} {len(k['people'])} people  {np.mean([a for a, _ in k['people'].values()]):.4f} -> {np.mean([b for _, b in k['people'].values()]):.4f}  {ci([b - a for a, b in k['people'].values()])}") for s, k in x.items()]
    print("ALL", len(d), "people", ci(d), " two-sided sign flip p", round(flip(d), 5)); raise SystemExit
out = {}
for spec in sys.argv[2:]:
    q = spec.split(":"); set_, key, d0, d1 = q[0].replace("~", ":"), *q[1:4]; who = q[4] if len(q) > 4 else "all"; Y = {r["run"]: (r["sub"], r["Ynb"][FIRST:].astype(float)) for r in runs_of(set_, ["cf2"])}; o, S = {}, {}
    for w, d in enumerate((d0, d1)):
        for f in sorted(Path(d).glob("*.npz")):
            z = np.load(f)
            for k in z.files:
                if k.startswith(key + "|"):
                    n = k.split("|")[1]; s = Y[n][0]
                    if who == "all" or (s in HELD) == (who == "held"): o.setdefault((s, n), {}).setdefault(w, []).append(corr(z[k].astype(float), Y[n][1]))
    c, z0 = {"ens": "other", "nostate": "other0"}[key], {}
    for f in sorted(Path(d1).glob("*.npz")):
        z = np.load(f); [z0.setdefault(Y[k.split("|")[1]][0], []).append(corr(z[k].astype(float), Y[k.split("|")[1]][1]).mean() - np.mean(o[Y[k.split("|")[1]][0], k.split("|")[1]][0])) for k in z.files if k.startswith(c + "|") and (Y[k.split("|")[1]][0], k.split("|")[1]) in o]
    for (s, n), v in o.items():
        if len(v) == 2: S.setdefault(s, []).append([np.mean(v[0], 0), np.mean(v[1], 0)])
    P = {s: np.mean(v, 0) for s, v in S.items()}; a, b = [np.array([P[s][w].mean() for s in sorted(P)]) for w in (0, 1)]; out[f"{set_} {who}"] = dict(key=key, people={s: [float(P[s][0].mean()), float(P[s][1].mean())] for s in sorted(P)}, by_signal=np.mean([v[1] - v[0] for v in P.values()], 0).round(4).tolist())
    print(f"{set_} {who} [{key}] {len(P)} people, {sum(len(v) for v in S.values())} scans: {a.mean():.4f} -> {b.mean():.4f}, {ci(b - a)}  p {flip(b - a):.5f} | by signal", " ".join(f"{t} {x:+.3f}" for t, x in zip(("cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"), out[f"{set_} {who}"]["by_signal"])))
    if z0: print("    with the heart of another person, same weights:", ci([np.mean(v) for v in z0.values()]), "against no heart"); out[f"{set_} {who}"]["other_heart"] = {k: float(np.mean(v)) for k, v in z0.items()}
json.dump(out, open(sys.argv[1], "w"))
