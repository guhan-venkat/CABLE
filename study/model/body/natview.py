"""Part I: which recording adds how much, in the one set that has them all (NATVIEW, first day).

    python natview.py BODYDIR HEART_RUN OUTDIR PROCS [eye]
BODYDIR: npz files of body.py and timing.json. HEART_RUN: the G1 run with the heart, whose picks (lam, h) are kept. Without `eye`: all runs with a belt, arms without the eye; with `eye`: the runs with an eye tracker in time with the EEG, all arms.
Model: the linear model of cablea.py, first member, no alertness term (as in G1); the strength of every further input is picked in the order heart, breathing, eye by leaving out one training person at a time."""
import os, sys; sys.path[:0] = ["/data/code/model18", os.environ.get("SWAP", "/data/code/swap")]
from cablea import *
import heart
LAM0 = [1., 3., 10., 30., 100., 300., 1000., 3000.]; HS = (3., 10., 30., 100.); SET = "CV8:nat"
def fit(X, Y, subs, tr, lam):
    """weights and mean score of the left-out training people (the estimator of cablea.py)"""
    pers = sorted({subs[i] for i in tr}); N, b = {}, {}
    for q in pers:
        ii = [i for i in tr if subs[i] == q]; Xp = np.concatenate([X[i] - X[i].mean(0) for i in ii]); Yp = np.concatenate([Y[i] for i in ii]); e, U = eigh(Xp.T @ Xp, check_finite=False); e = np.maximum(e, 1e-9); s = np.sqrt(e); d = 1 / (CFG["rho"] * e + lam); N[q] = (s * np.sqrt(d))[:, None] * U.T; b[q] = (U * (s * d)) @ ((U.T @ (Xp.T @ Yp)) / s[:, None])
    A, v = sum(x.T @ x for x in N.values()), sum(b.values()); I = np.arange(len(A))
    def solve(S, u): S = S.copy(); S[I, I] += 1; return cho_solve(cho_factor(S, lower=True, overwrite_a=True, check_finite=False), u, check_finite=False)
    sc = []
    for q in pers: w = solve(A - N[q].T @ N[q], v - b[q]); sc.append(np.mean([corr(X[i] @ w, Y[i]).mean() for i in tr if subs[i] == q]))
    return solve(A, v), float(np.mean(sc))
def rows(z, key, n): x = z[key]; return x[np.minimum(np.arange(n), len(x) - 1)]
def job(a):
    sp, bd, hr, out, eye = a; p = Path(out) / f"{sp}.npz"
    if p.exists(): return sp, "there"
    t0 = time.time(); m = "m01"; cfg = MEM[m]; T = json.load(open(Path(bd) / "timing.json")); T = {x["run"]: x for x in T}; allr = runs_of(SET, cfg["fams"]); trs, tes = splits_of(SET, allr, "tv")[sp]; nm0 = [r["run"].split(":")[-1] for r in allr]
    keep = [i for i in range(len(allr)) if usable(T, nm0[i], bd, eye)]; tr0, te0 = [i for i in trs if i in set(keep)], [i for i in tes if i in set(keep)]; o = tr0 + te0; runs = [allr[i] for i in o]; tr, te = list(range(len(tr0))), list(range(len(tr0), len(o))); nm = [r["run"] for r in runs]; subs = [r["sub"] for r in runs]; use = tr + te
    F = [b9lib.featurize(r, cfg) for r in runs]; n = [int(r["valid"].sum()) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]; A = [alertness(r) for r in runs]; VR = [vols(r) for r in runs]; Y = [zs(r["Ynb"][v].astype(np.float64)) for r, (v, _) in zip(runs, VR)]
    G, _ = design(F, runs, n, mm, A, VR, tr, te, lag_basis()); del F; pk = json.loads(str(np.load(Path(hr) / f"{sp}.npz")["picked_nostate"])); lam, h = pk["lam"], pk["h"]; Z = [np.load(Path(bd) / f"{x.split(':')[-1]}.npz", allow_pickle=True) for x in nm]; nb = [len(r["valid"]) for r in runs]
    raw = dict(heart=[heart.rows(r) for r in runs], breath=[rows(z, "breath", k) for z, k in zip(Z, nb)])
    if eye: sh = [int(round(T[x.split(":")[-1]]["eye_lag"] / .8)) for x in nm]; raw["eye"] = [np.r_[np.repeat(z["eye"][:1], max(s, 0), 0), z["eye"][max(-s, 0):]][np.minimum(np.arange(k), len(z["eye"]) + s - 1)] for z, s, k in zip(Z, sh, nb)]      # shifted to the clock of the EEG
    far = {i: next(k for k in te[te.index(i) + 1:] + te + tr if subs[k] != subs[i]) for i in te}; M, O = {}, {}
    for k, v in raw.items(): M[k] = heart.maps(dict(enumerate(v)), use, tr, VR); O[k] = heart.maps({**dict(enumerate(v)), **{i: np.resize(v[far[i]], (len(v[i]), v[i].shape[1])) for i in te}}, use, tr, VR)
    R, info, S = {}, {}, dict(heart=h)
    def X(ks, swap=None, only=None): return {i: np.concatenate([G[i] if k == "eeg" else np.sqrt(S[k]) * (O if k == swap and i in te else M)[k][i] for k in ks], 1) for i in (only or use)}
    def arm(name, ks, lams, pick=None, swap=None):
        """pick: the input whose strength is chosen here; swap: also scored with this input of another person"""
        best = None
        for l in lams:
            for b in (HS if pick else (None,)):
                if pick: S[pick] = b
                w, sc = fit(X(ks), Y, subs, tr, l); best = (sc, w, l, b) if best is None or sc > best[0] else best
        if pick: S[pick] = best[3]
        x = X(ks, only=te); R.update({f"{name}|{nm[i]}": (x[i] @ best[1]).astype(np.float32) for i in te}); info[name] = dict(lam=best[2], inner=round(best[0], 4), **{k: S[k] for k in ks if k in S})
        if swap: x = X(ks, swap, te); R.update({f"{name}~{swap}|{nm[i]}": (x[i] @ best[1]).astype(np.float32) for i in te})
    arm("eeg", ["eeg"], [lam]); arm("eeg+heart", ["eeg", "heart"], [lam]); arm("eeg+heart+breath", ["eeg", "heart", "breath"], [lam], "breath", "breath"); arm("eeg+breath", ["eeg", "breath"], [lam])
    if eye: arm("eeg+heart+breath+eye", ["eeg", "heart", "breath", "eye"], [lam], "eye", "eye"); arm("eeg+eye", ["eeg", "eye"], [lam])
    S.update(dict.fromkeys(M, 1.))                                       # without the EEG: equal strength, penalty picked
    for ks in (["heart"], ["breath"], ["heart", "breath"]) + ((["eye"], ["heart", "breath", "eye"]) if eye else ()): arm("+".join(ks), ks, LAM0)
    p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, **R, info=json.dumps(info)); return sp, len(tr), len(te), info, round(time.time() - t0)
def usable(T, n, bd, eye):
    f = Path(bd) / f"{n}.npz"
    if not f.exists() or n not in T: return False
    z = np.load(f, allow_pickle=True)
    if "breath" not in z.files: return False
    x = T[n]; return True if not eye else "eye" in z.files and x.get("eye_r") is not None and abs(x["eye_r"]) >= .15 and abs(x["eye_r"]) >= 1.5 * x["eye_second"]
if __name__ == "__main__":
    import multiprocessing as mp
    bd, hr, out, procs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); eye = len(sys.argv) > 5 and sys.argv[5] == "eye"; runs = runs_of(SET, ["cf2"]); T = {x["run"]: x for x in json.load(open(Path(bd) / "timing.json"))}; ok = [r for r in runs if usable(T, r["run"].split(":")[-1], bd, eye)]; print(len(runs), "runs,", len(ok), "used,", len({r["sub"] for r in ok}), "people", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(s, bd, hr, out, eye) for s in splits_of(SET, runs, "tv")]): print(*x, flush=True)
    print("NATVIEW_INPUTS_DONE", flush=True)
