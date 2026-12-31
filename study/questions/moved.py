"""Part P, question 4: how good are filled gaps at the moments in which the person really moved?  Stored predictions of ../model/fill.py: gaps of 10 or 20 volumes, every volume of a scan hidden once, the EEG inside the gap as recorded.
    python moved.py SET OUT.json FD with=DIR [without=DIR] fmri=DIR      run it from the folder of the model; FD: folder and form of the movement files, like '/data/fmri2/rest/sub-{p}-run{s}.npz' ({n}: name of the scan)
Volumes are grouped by the largest framewise displacement of the volume and its two neighbours. r over the hidden volumes of a group inside one pass of a scan (every pass hides one half; at least 20 volumes), mean of 7 signals, passes and scans averaged inside a person: the statistic of ../model/score_final.py.
CLEAN=1: head movement (six parameters, their changes, the framewise displacement of the volume and of the five before it, and the squares of all) is first regressed out of the measured signals and out of every estimate, over the whole scan."""
import os, re, sys; sys.path[:0] = [os.getcwd()]
from score_fill import *
GROUPS = {"below .2 mm": (0, .2), ".2 to .5 mm": (.2, .5), "above .5 mm": (.5, 99)}; rng = np.random.default_rng(0); CLEAN = os.environ.get("CLEAN") == "1"
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); s = np.abs((rng.choice([-1., 1.], (100000, len(d))) * d).mean(1)); return [round(float(v), 4) for v in (d.mean(), d.mean() - h, d.mean() + h)] + [int((d > 0).sum()), len(d), float((1 + (s >= abs(d.mean()) - 1e-12).sum()) / 100001)]
set_, out, form, D = sys.argv[1].replace("~", ":"), sys.argv[2], sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:]); Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs_of(set_, ["cf2"])}; P = {k: load(v) for k, v in D.items()}; res = {}
def file(n): n = n.split(":")[-1]; m = re.match(r"sub-?(\d+)-(?:scan|run)(\d+)", n); return np.load(form.format(n=n, p=m[1] if m else "", q=int(m[1]) if m else "", s=int(m[2]) if m else ""), allow_pickle=True)
def nuisance(n, N):
    z = file(n); f, mo = np.nan_to_num(z["fd"].astype(float)), np.nan_to_num(z["motion"].astype(float)); L = np.stack([np.r_[np.zeros(k), f[:len(f) - k]] for k in range(6)], 1); X = np.c_[mo, np.r_[mo[:1] * 0, np.diff(mo, axis=0)], L][FIRST:FIRST + N]; X = zs(X); X = np.c_[np.ones(len(X)), X, zs(X ** 2)]; return X
def clean(x, X, ok): b = np.linalg.lstsq(X[ok], x[ok], rcond=1e-6)[0]; return x - X @ b
def fd(n):
    x = np.nan_to_num(file(n)["fd"].astype(float)); return np.maximum(x, np.maximum(np.r_[0, x[:-1]], np.r_[x[1:], 0]))[FIRST:]
for q in (10, 20):
    S = {}
    for name, p in P.items():
        k = ("gap", q, "joint" if name == "fmri" else "fin", "-")
        if k not in p: continue
        for n, v in p[k].items():
            y, f = Y[n], fd(n)[:len(Y[n])]; x = np.mean(v, 0); ok = np.isfinite(x[:, 0]); assert len(f) == len(y), (n, len(f), len(y))
            if CLEAN: X = nuisance(n, len(y)); y, x = clean(y, X, ok), clean(np.where(ok[:, None], x, 0), X, ok)
            for g, (lo, hi) in GROUPS.items():
                for b in (0, 1):
                    m = ok & (f >= lo) & (f < hi) & ((np.arange(len(y)) // q) % 2 == b)
                    if m.sum() >= 20: S.setdefault(g, {}).setdefault(name, {}).setdefault(person(n.split(":")[-1]), []).append(corr(x[m], y[m]).mean())
    for g, s in S.items():
        U = sorted(set.intersection(*[set(v) for v in s.values()])); v = {a: np.array([np.mean(b[u]) for u in U]) for a, b in s.items()}; res[f"{q}|{g}"] = dict(people=U, r={a: np.round(b, 5).tolist() for a, b in v.items()}, passes=sum(len(b) for b in s["with"].values()))
        if len(U) < 3: continue
        print(f"{set_} gaps of {q}, {g}: {len(U)} people, {res[f'{q}|{g}']['passes']} passes | " + " | ".join(f"{a} {b.mean():.3f}" for a, b in v.items()) + " | gain over the fMRI alone " + str(ci(v["with"] - v["fmri"])))
    a, b = (res.get(f"{q}|{g}") for g in ("below .2 mm", ".2 to .5 mm"))
    if a and b:
        U = sorted(set(a["people"]) & set(b["people"])); G = [np.array([x["r"]["with"][x["people"].index(u)] - x["r"]["fmri"][x["people"].index(u)] for u in U]) for x in (a, b)]
        if len(U) > 3: res[f"{q}|both"] = dict(people=U, still=G[0].tolist(), moved=G[1].tolist()); print(f"   same {len(U)} people: gain in still volumes {G[0].mean():+.3f}, in moved volumes {G[1].mean():+.3f} ({G[1].mean() / G[0].mean():.0%}), difference {ci(G[1] - G[0])}")
json.dump(res, open(out, "w"))
