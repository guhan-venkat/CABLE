"""What a reader gets who follows the model section of methods.tex word for word. First member, five untouched people, trained on 17; lambda (and g) and h picked inside the training people for every version.
The text does not give three scalings that the model uses: the components keep their own size (times the root of variance / largest variance), the functions of the delay are multiplied by the root of their eigenvalue, the covariance features are weighted down to the
number of power features. Versions: as used; each scaling left out; all three left out.      python hc_text.py PROCS"""
import json, sys, time
import multiprocessing as mp
import numpy as np
import hc_core as c
import hc_fit as f
from hc_mine import targets, summary

V = {"as used": (1, 1, 1), "components all of size 1": (0, 1, 1), "delay functions of length 1": (1, 0, 1), "covariances not weighted": (1, 1, 0), "none of the three": (0, 0, 0)}
LAMS = (1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5)


def scores_noweight():
    """as hc_fit.prep for m01, without the weight on the covariance features"""
    p = f.W / "nb5" / "z_m01_nw.npz"
    if p.exists(): return p
    tr, te = f.split("nb5"); fams = c.MEMBERS["m01"]; F, n, mu, C = {}, 0, 0.0, 0.0
    for s in tr + te:
        x, v, _ = c.read(s, fams); e = c.eeg_inputs(x, v, fams); D1, D2 = (x[k].shape[1] for k in fams); e[:, D1:] /= np.sqrt(D1 / D2)
        if s in tr: q = e[v]; n += len(q); mu = mu + q.sum(0); C = C + q.T @ q
        F[f.key(s)] = e.astype(np.float32)
    mu = mu / n; lam, U = c.eigsh(C / n - np.outer(mu, mu), k=40, which="LA", tol=1e-9, v0=np.ones(len(C))); o = np.argsort(-lam); lam, U = lam[o], U[:, o]
    np.savez(p, lam=lam, **{k: (c.scale_run((x.astype(np.float64) - mu) @ U, lam) * np.sqrt(lam / lam[0])).astype(np.float32) for k, x in F.items()}); return p


def job(a):
    v, (comp, lagf, fam) = a; D = f.common("nb5"); z = np.load(f.W / "nb5/z_m01.npz" if fam else scores_noweight()); lam = z["lam"]; B = c.lag_functions(bool(lagf)); s = 1.0 if comp else np.sqrt(lam[0] / lam)
    G = {k: c.lagged(z[k].astype(float) * s, D["row"][k], B) for k in D["tr"] + D["te"]}
    if not lagf:                                 # the heart goes through the same functions
        X = {q["set"] + ":" + q["run"]: c.hold(c.heart_numbers(np.load(c.EV / f"heart/nb/{q['run']}.npz")["t"], len(z[f.key(q)]))) for q in sum(f.split("nb5"), [])}; H = {k: c.lagged(c.heart_z(x, D["var"]["saved"]), D["row"][k], B) for k, x in X.items()}
    else: H = D["H"]["saved"]
    out = {}; best = None
    for g in c.GS:
        E = G if g == 0 else {k: np.hstack([G[k], np.sqrt(g) * D["A"][k] * G[k]]) for k in G}
        for l in LAMS:
            o = {}; f.run_one(D, E, l, o, "x"); sc = f.inner_score(D, ["m"], {"m": o}, "x")
            if best is None or sc > best[0]: best = (sc, g, l, o, E)
    sc, g, l, o, E = best; hb = None
    for h in c.HS:
        q = {}; f.run_one(D, {k: np.hstack([E[k], np.sqrt(h) * H[k]]) for k in E}, l, q, "x"); s2 = f.inner_score(D, ["m"], {"m": q}, "x")
        if hb is None or s2 > hb[0]: hb = (s2, h, q)
    Y, P = targets(["nb"]); r = [c.per_person({k: c.corr(d[f"te|x|{k}"].astype(float), Y[k]) for k in D["te"]}, P) for d in (o, hb[2])]
    return v, dict(g=g, lam=l, h=hb[1], inner=[sc, hb[0]], eeg=float(np.mean(list(r[0].values()))), both=float(np.mean(list(r[1].values()))), gain=summary([r[1][p] - r[0][p] for p in r[0]]))


if __name__ == "__main__":
    t0 = time.time(); scores_noweight(); res = {}
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=1) as pool:
        for v, x in pool.imap(job, list(V.items())): res[v] = x; print(f"{v:30s} g {x['g']} lam {x['lam']:.0f} h {x['h']:.0f}  inner {x['inner'][0]:.4f} -> {x['inner'][1]:.4f}   five people: EEG {x['eeg']:.4f}, with heart {x['both']:.4f}, gain {x['gain']['mean']:+.4f} {x['gain']['up']}/5  ({time.time() - t0:.0f} s)", flush=True)
    (c.OUT / "text_versions.json").write_text(json.dumps(res, indent=1)); print("DONE")
