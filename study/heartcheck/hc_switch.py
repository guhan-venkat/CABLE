"""AFTER reading heart.py: my model with the definitions of the code put in one at a time, to find what explains the difference to the saved predictions.
    python hc_switch.py nb5|ucl PROCS       twelve members, the g and lambda picked before; h picked inside the training people for every variant
numbers: as in heart.rows (window shifted by the 0.2 s, at least 4 valid intervals in the 12 s for both numbers, both held together, 5 ms added before the log, the first value also used for the rows before it)
start:   starting variance = mean over the training scans of the variance within the scan;   weight: 75 grid points for the start value instead of 1,000"""
import json, sys, time
import multiprocessing as mp
import numpy as np
import hc_core as c
import hc_fit as f
from hc_mine import targets


def numbers_code(t, n):
    t = np.asarray(t, float); d = np.diff(t); ok = (d > .4) & (d < 1.8); e, d = t[1:][ok] + .2, d[ok]; x = np.full((n, 2), np.nan)
    for k in range(n):
        b = (k + 1) * .8; q = d[(e > b - 12) & (e <= b)]
        if len(q) >= 4: x[k] = 60 / q[-4:].mean(), np.log(q.std() + .005)
    ok = np.isfinite(x[:, 0]); return x[np.maximum.accumulate(np.where(ok, np.arange(n), np.argmax(ok)))], int(np.argmax(ok)), float((~ok).mean())


VARS = {"mine": (0, 0, 0), "numbers": (1, 0, 0), "start": (0, 1, 0), "weight": (0, 0, 1), "numbers+start": (1, 1, 0), "all three (= code)": (1, 1, 1)}


def hearts(name, D):
    tr, te = f.split(name); X = {0: {}, 1: {}}
    for s in tr + te:
        k = f.key(s); t = np.load(c.EV / "heart" / s["set"] / f"{s['run']}.npz")["t"]; n = len(c.read(s, ())[1])
        X[0][k], X[1][k] = c.hold(c.heart_numbers(t, n)), numbers_code(t, n)[0]
    out = {}
    for v, (a, b, w) in VARS.items():
        var = np.mean([np.nanvar(X[a][k], 0) for k in D["tr"]], 0) if b else c.heart_var([X[a][k] for k in D["tr"]])
        n0, c.N0 = c.N0, 75.0 if w else 1000.0
        z = {k: heart_z(x, var, c.N0) for k, x in X[a].items()}; c.N0 = n0
        out[v] = {k: c.lagged(q, D["row"][k], D["B"]) for k, q in z.items()}
    return out


def heart_z(x, var0, n0):
    z = np.zeros_like(x)
    for j in range(x.shape[1]):
        i = int(np.flatnonzero(np.isfinite(x[:, j]))[0]); z[i:, j] = c.scale_run(x[i:, j:j + 1], var0[j], n0)[:, 0]
    return z


def job(a):
    name, m, t = a; D = f.common(name); G = f.eeg_maps(name, m, D); HV = hearts(name, D); g, l = (float(x) for x in t.split("_")); E = G if g == 0 else {k: np.hstack([G[k], np.sqrt(g) * D["A"][k] * G[k]]) for k in G}; out = {}
    for v, H in HV.items():
        for h in c.HS: f.run_one(D, {k: np.hstack([E[k], np.sqrt(h) * H[k]]) for k in E}, l, out, f"{v}_{h:.0f}")
    p = f.W / name / f"switch_{m}.npz"; np.savez(p, **out); return m


if __name__ == "__main__":
    name, procs = sys.argv[1], int(sys.argv[2]); ms = list(c.MEMBERS); t0 = time.time(); pk = json.loads((f.W / name / "pick_12.json").read_text()); t = pk["full" if name == "nb5" else "g0"]
    todo = [(name, m, t) for m in ms if not (f.W / name / f"switch_{m}.npz").exists()]
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, todo): print(x, round(time.time() - t0), "s", flush=True)
    D = f.common(name); Z = {m: np.load(f.W / name / f"switch_{m}.npz") for m in ms}; d = "nb" if name == "nb5" else "ucl"; Y, P = targets([d])
    q = np.load({"nb5": "/data/out/g/held/held5.npz", "ucl": "/data/out/g/ucl/ucl.npz"}[name]); kk = {"nb5": "ens", "ucl": "nostate"}[name]; theirs = {k.split("|")[1] if ":" in k else "nb:" + k.split("|")[1]: q[k].astype(float) for k in q.files if k.startswith(kk + "|")}
    print("their pick:", str(q["picked"]), str(q["picked_nostate"]), "their inner r:", np.round(q["inner"], 5)); rep = dict(their_pick=str(q["picked"]), their_pick_g0=str(q["picked_nostate"]), their_inner=[float(x) for x in q["inner"]], variants={})
    for v in VARS:
        sc = {h: f.inner_score(D, ms, Z, f"{v}_{h:.0f}") for h in c.HS}; h = max(sc, key=sc.get); A = {k: np.mean([Z[m][f"te|{v}_{h:.0f}|{k}"].astype(float) for m in ms], 0) for k in D["te"]}; ag = [c.corr(A[k], theirs[k]).mean() for k in A]; ra, rb = (c.per_person({k: c.corr(x[k], Y[k]) for k in A}, P) for x in (A, theirs))
        rep["variants"][v] = dict(h=h, inner={str(x): y for x, y in sc.items()}, agreement=float(np.mean(ag)), lowest=float(np.min(ag)), r=float(np.mean(list(ra.values()))), theirs=float(np.mean(list(rb.values()))), largest_value_difference=float(max(np.abs(A[k] - theirs[k]).max() for k in A)))
        print(f"{v:22s} h {h:4.0f}  inner {sc[h]:.5f}  agreement {np.mean(ag):.6f} lowest {np.min(ag):.6f}  r {rep['variants'][v]['r']:.4f} theirs {rep['variants'][v]['theirs']:.4f}  largest difference of a value {rep['variants'][v]['largest_value_difference']:.2e}", flush=True)
    (c.OUT / f"switch_{name}.json").write_text(json.dumps(rep, indent=1)); print("DONE", round(time.time() - t0), "s")
