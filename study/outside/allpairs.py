"""After the lock, exploratory. Outside against inside in every signal, not only where the protocol looked, and the mean over all 64 regions.   python allpairs.py predictions.npz OUT.json
Paired: same person, same day, same fMRI run as truth, averaged inside a person. Correction for 64 regions: largest |t| over the regions under joint sign flips of the people (20,000)."""
import json, sys; sys.dont_write_bytecode = True
import numpy as np
import scoring as S
z = np.load(sys.argv[1]); names = [str(n) for n in z["signals"]]; run = [str(x) for x in z["truth_runs"]]; T = z["truth"].astype(float); f = lambda q: f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] p {q['p']:.4f} above {q['above']}/{q['n']}"; out = {}; rng = np.random.default_rng(11)
def table(arm, ver):
    P = z[f"P_{arm}"].astype(float); rec = [str(x) for x in z[f"recordings_{arm}"]]; o = {"out": {}, "off": {}, "on": {}}
    for r, n in z[f"pairs_{arm}"]:
        r, n = str(r), str(n)
        if S.version(r) == ver: o[S.kind(r)][S.person(r), S.session(r), n] = S.corr(P[rec.index(r)], T[run.index(n)])
    return o
def per(d):
    q = {}; [q.setdefault(k[0], []).append(v) for k, v in d.items()]; return {p: np.mean(v, 0) for p, v in q.items()}
for arm in ("rest", "all", "chk"):
    for ver in ("", "n"):
        t = table(arm, ver); lab = f"{arm}{' notch' if ver else ''}"
        for k in t: out[f"{lab} | {k} | mean of 64 regions"] = S.group([v[:64].mean() for v in per(t[k]).values()])
        for a, b in (("out", "on"), ("out", "off"), ("off", "on")):
            d = per({k: t[a][k] - t[b][k] for k in t[b] if k in t[a]}); D = np.array(list(d.values())); out[f"{lab} | {a} minus {b} | mean of 64 regions"] = S.group(D[:, :64].mean(1)); X = D[:, :64]; n = len(X); tv = lambda m, s2: m / np.sqrt((s2 - m ** 2) * n / (n - 1) / n); s2 = (X ** 2).mean(0); t0 = tv(X.mean(0), s2); mx = np.array([np.abs(tv((rng.choice([-1, 1], n)[:, None] * X).mean(0), s2)).max() for _ in range(20000)]); pc = (1 + (mx[:, None] >= np.abs(t0) - 1e-12).sum(0)) / 20001
            out[f"{lab} | {a} minus {b} | regions"] = {names[i]: dict(S.group(X[:, i]), p_corrected=round(float(pc[i]), 4)) for i in range(64)}
        for k in t: out[f"{lab} | {k} | Thalamus"] = S.group([v[names.index("Thalamus")] for v in per(t[k]).values()])
days = {}; [days.setdefault(S.person(n), []).append(n) for n in run]; out["real fMRI, day against day | mean of 64 regions"] = S.group([S.corr(T[run.index(v[0])][:, :64], T[run.index(v[1])][:, :64]).mean() for v in days.values() if len(v) == 2]); print("real fMRI day against day", f(out["real fMRI, day against day | mean of 64 regions"]))
json.dump(out, open(sys.argv[2], "w"), indent=1)
for lab in ("rest", "rest notch", "all", "chk", "chk notch"):
    for k in ("out", "off", "on", "out minus on", "out minus off"): print(f"{lab:11s} mean of 64 | {k:14s}", f(out[f"{lab} | {k} | mean of 64 regions"]))
    for k in ("out minus on", "out minus off"): q = out[f"{lab} | {k} | regions"]; print(f"{lab:11s} regions, {k}: p<.05 uncorrected", sum(v["p"] < .05 for v in q.values()), "of 64, corrected", [(n, f(v), v["p_corrected"]) for n, v in q.items() if v["p_corrected"] < .05], "| Thalamus", f(q["Thalamus"]), "corrected", q["Thalamus"]["p_corrected"])
print({k: f(out[f"rest | {k} | Thalamus"]) for k in ("out", "off", "on")}, {k: f(out[f"rest notch | {k} | Thalamus"]) for k in ("out", "off", "on")})
print("DONE allpairs")
