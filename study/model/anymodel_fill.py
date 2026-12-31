"""Gap filling with the prediction of ANY model for unseen people as the prior mean; the rest is the noise model of fill.py, the same recipe for every model.

    python anymodel_fill.py SET OUT.json PROCS NAME=KIND:PATH ...        (kinds: see versus.py; the first model is compared with the others)

For each test person the scale of the prediction (one number per signal) and the autocovariance of the error come from the out-of-sample predictions of the other test people.
The estimate is the conditional mean given the volumes around the gap (unfiltered; the completed scan is filtered, as in fill.py). `none` uses no EEG model, one signal at a time.
No weights move here (that step needs a linear model), and every model uses the EEG before the volume alone, as it was trained."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from versus import *
from fill import acov, krige, GAPS, butter, filtfilt
from multiprocessing import get_context
def person_job(a):
    u, name = a; P = MODELS[name]; oth = [n for n in Y if person(n) != u]; d = {}
    b = np.array([sum((P[n][:, s] * Zr[n][:, s]).sum() for n in oth) / max(1e-9, sum((P[n][:, s] ** 2).sum() for n in oth)) for s in range(7)]); S = acov([Zr[n] - b * P[n] for n in oth])
    for n in [n for n in Y if person(n) == u]:
        N = len(Y[n]); al = np.arange(N); mu = b * P[n]; Z = np.zeros((N, 1))
        for q in GAPS:
            if q > N // 2: continue
            rs = []
            for H in [al[(al // q) % 2 == k] for k in (0, 1)]:
                O = np.setdiff1d(al, H); y = Yr[n][FIRST:][O]; c, s = y.mean(0), y.std(0) + 1e-9; x = np.zeros((N, 7)); x[O] = (y - c) / s
                x[H] = krige([(0, O, mu[O], Z[O], x[O])], (0, H, mu[H], Z[H]), S); rs.append(corr(filtfilt(*LP, np.concatenate([Yr[n][:FIRST], x * s + c]), axis=0)[FIRST:][H], Y[n][H]).mean())
            d.setdefault(q, []).append(np.mean(rs))
    return u, name, {q: float(np.mean(v)) for q, v in d.items()}, float(np.mean([corr(P[n], Y[n]).mean() for n in Y if person(n) == u])) if name != "none" else 0.
if __name__ == "__main__":
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); runs = {r["run"]: r for r in runs_of(set_, ["cf2"])}; tr_s = next(iter(runs.values()))["tr"]; LP = butter(5, .15 / (.5 / tr_s), "low"); Y = {n: r["Ynb"][FIRST:].astype(float) for n, r in runs.items()}
    MODELS = {}
    for a in sys.argv[4:]:
        n, k = a.split("=", 1); MODELS[n] = read(k, Y)
    ids = set.intersection(*[set(m) for m in MODELS.values()]); use = {i[1] for i in ids}; assert len(use) == len(ids), "a scan is predicted twice"; MODELS = {n: {i[1]: p[i] - p[i].mean(0) for i in ids} for n, p in MODELS.items()}; Y = {n: y for n, y in Y.items() if n in use}; Yr = {n: runs[n]["Yraw"].astype(float) for n in Y}; Zr = {n: zs(y[FIRST:]) for n, y in Yr.items()}; MODELS["none"] = {n: 0 * y for n, y in Y.items()}; U = sorted({person(n) for n in Y}); print(set_, len(Y), "scans", len(U), "people")
    R = {}
    with get_context("fork").Pool(procs) as pool:
        for u, n, g, r in pool.imap_unordered(person_job, [(u, n) for n in MODELS for u in U]): R.setdefault(n, {})[u] = dict(g, alone=r)
    ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); a = next(iter(MODELS)); res = {n: {str(q): [R[n][u][q] if q in R[n][u] else None for u in U] for q in ["alone", *GAPS] if any(q in R[n][u] for u in U)} for n in R}
    json.dump(dict(set=set_, people=U, r=res), open(out, "w"))
    for q in ["alone", *GAPS]:
        if str(q) not in res[a]: continue
        v = {n: np.array([x if x is not None else np.nan for x in res[n][str(q)]]) for n in res}; ok = np.isfinite(v[a]); print(f"== {'whole scan, no fMRI' if q == 'alone' else f'gaps of {q} volumes'} ({ok.sum()} people): " + " | ".join(f"{n} {x[ok].mean():.4f}" for n, x in v.items()))
        for n in res:
            if n != a and not (n == "none" and q == "alone"): d = (v[a] - v[n])[ok]; print(f"   {a} minus {n}: {d.mean():+.4f} [{d.mean() - ci(d):+.4f}, {d.mean() + ci(d):+.4f}] {(d > 0).sum()}/{len(d)} p {flip(d):.5f}")
