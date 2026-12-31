"""Scores of my own predictions only (nothing of the project's output is read). r per person: mean over the 7 signals, then over the scans.
    python hc_mine.py TAG file.npz [file.npz ...]"""
import json, sys, time
import numpy as np
from scipy.stats import t as tdist
import hc_core as c


def targets(sets):
    Y, P = {}, {}
    for d in sets:
        for s in c.scans(d):
            y = np.load(c.EV / f"mel/{s['run']}.npz")["Ynb"] if d == "nb" else np.load(s["file"])["Ynb"]
            Y[f"{d}:{s['run']}"] = y[c.FIRST:].astype(np.float64); P[f"{d}:{s['run']}"] = s["sub"]
    return Y, P


def score(p, y):
    return c.corr(p, y) if p.ndim == 2 else np.mean([c.corr(q, y) for q in p], 0)


def summary(x):
    x = np.asarray(x, float); m, n = x.mean(), len(x); h = tdist.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return dict(mean=round(float(m), 4), low=round(float(m - h), 4), high=round(float(m + h), 4), up=int((x > 0).sum()), n=n)


if __name__ == "__main__":
    res = dict(written=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    for f in sys.argv[2:]:
        z = np.load(f); sets = {k.split("|")[1].split(":")[0] for k in z.files}; Y, P = targets(sets); arms = list(dict.fromkeys(k.split("|")[0] for k in z.files)); out = {}
        for a in arms: out[a] = {p: round(v, 5) for p, v in c.per_person({k.split("|")[1]: score(z[k].astype(np.float64), Y[k.split("|")[1]]) for k in z.files if k.split("|")[0] == a}, P).items()}
        res[f.split("/")[-1][:-4]] = out; print("==", f.split("/")[-1])
        for a in arms:
            if "_m" in a and a.count("_") >= 2 and a.split("_")[-1] not in ("m01",): continue
            v = np.array(list(out[a].values())); s = summary(v); print(f"  {a:26s} {s['mean']:.4f}  people {len(v)}", end="")
            base = {"both_full": "eeg_full", "both_g0": "eeg_g0", "other_full": "eeg_full", "other_g0": "eeg_g0"}.get("_".join(a.split("_")[:2]))
            if base:
                if a.split("_")[-1].startswith("m") and a.split("_")[-1][1:].isdigit(): base += "_" + a.split("_")[-1]
                d = summary(v - np.array(list(out[base].values()))); print(f"   minus {base}: {d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}] up in {d['up']} of {d['n']}", end="")
            print()
    json.dump(res, open(c.OUT / f"scores_{sys.argv[1]}.json", "w"), indent=1)
