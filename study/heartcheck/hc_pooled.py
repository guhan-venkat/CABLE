"""The pooled test, from the project's saved predictions, with my own scoring code.
    python hc_pooled.py score OUT.json SET:KEY:DIR_WITHOUT:DIR_WITH[:KEY_OTHER] ...       r per person on this machine
    python hc_pooled.py pool OUT.json A.json B.json                                         the test over all people"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist, ttest_1samp
import hc_core as c
from hc_mine import targets


def get(d, key):
    out, meta = {}, []
    for f in sorted(Path(d).glob("*.npz")):
        z = np.load(f)
        for k in z.files:
            if k.startswith(key + "|"): out[k.split("|")[1]] = z[k].astype(np.float64)
        meta.append({k: (str(z[k]) if k != "inner" else [round(float(x), 5) for x in z[k]]) for k in ("picked", "picked_nostate", "inner") if k in z.files})
    return out, meta


def test(d, seed=0, draws=100000):
    d = np.asarray(d, float); n = len(d); m = d.mean(); h = tdist.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n); rng = np.random.default_rng(seed)
    s = np.concatenate([(rng.integers(0, 2, (10000, n)) * 2 - 1) @ d / n for _ in range(draws // 10000)])
    return dict(n=n, mean=float(m), low=float(m - h), high=float(m + h), up=int((d > 0).sum()), p_flip=float((1 + (np.abs(s) >= abs(m) - 1e-12).sum()) / (1 + draws)), p_t=float(ttest_1samp(d, 0).pvalue), largest_random_mean=float(np.abs(s).max()), median=float(np.median(d)))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        res = {}
        for a in sys.argv[3:]:
            q = a.split(":"); d, key, d0, d1 = q[:4]; other = q[4] if len(q) > 4 else None; Y, P = targets([d]); fix = lambda k: k if ":" in k else f"{d}:{k}"
            A, ma = get(d0, key); B, mb = get(d1, key); arms = {"without": A, "with": B, **({"other": get(d1, other)[0]} if other else {})}
            assert set(A) == set(B) and {fix(k) for k in A} <= set(Y), (len(A), len(B)); out = {}
            for nm, X in arms.items():
                rr = {fix(k): c.corr(v, Y[fix(k)]) for k, v in X.items()}; assert all(len(X[k]) == len(Y[fix(k)]) for k in X); out[nm] = c.per_person(rr, P)
                out[nm + "_signals"] = {p: np.mean([rr[k] for k in rr if P[k] == p], 0).round(5).tolist() for p in out[nm]}
            res[d] = dict(key=key, scans=len(A), of=len(Y), missing=sorted(set(Y) - {fix(k) for k in A})[:5] if d != "nb" else "tested people only", picked_without=ma, picked_with=mb, **out)
            print(d, key, "scans", len(A), "people", len(out["with"]), {k: round(float(np.mean(list(out[k].values()))), 4) for k in arms}, flush=True)
        json.dump(res, open(sys.argv[2], "w"), indent=1)
    else:
        R = {}
        for f in sys.argv[3:]: R.update(json.load(open(f)))
        out = dict(people={}, sets={}); D, O = [], []
        for d in ("nb", "nat", "ucl"):
            w, wo, ot = R[d]["with"], R[d]["without"], R[d].get("other"); g = [w[p] - wo[p] for p in w]; D += g; O += [ot[p] - wo[p] for p in w]
            out["sets"][d] = dict(without=float(np.mean(list(wo.values()))), with_heart=float(np.mean(list(w.values()))), other_heart=float(np.mean(list(ot.values()))), gain=test(g), other_minus_without=test([ot[p] - wo[p] for p in w])); out["people"][d] = {p: [round(wo[p], 4), round(w[p], 4), round(ot[p], 4)] for p in w}
        out["pooled"] = test(D); out["pooled_other"] = test(O); out["pooled_other"]["worse_in"] = int((np.array(O) < 0).sum()); m = [out["sets"][d]["gain"]["mean"] for d in out["sets"]]; out["mean_of_set_means"] = float(np.mean(m))
        json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps({k: out[k] for k in ("sets", "pooled", "pooled_other", "mean_of_set_means")}, indent=1))
