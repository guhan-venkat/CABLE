"""EEG alone and EEG plus heart, my own implementation.
    python hc_fit.py SPLIT STAGE PROCS [members]
SPLIT: nb5 (train on 17 NeuroBOLT people, test on the five untouched ones), ucl (train on 22 NeuroBOLT and 32 ds003768 people at rest, test on 16 UCL people).
STAGES in order: prep (component scores), eeg (all g and lambda, everybody in the training predicted without them), pick, heart (h at the picked g and lambda, saved beats and my own beats), pickh.
No stage prints an r of a test person; `lock` writes the picked predictions and their checksum; hc_compare.py scores them."""
import hashlib, json, sys, time
import multiprocessing as mp
import numpy as np
import hc_core as c

W = c.OUT / "fit"


def split(name):
    if name == "nb5":
        s = c.scans("nb")
        return [x for x in s if x["run"][:5] not in c.HELD], [x for x in s if x["run"][:5] in c.HELD]
    return c.scans("nb") + c.scans("rest"), c.scans("ucl")


key = lambda s: f"{s['set']}:{s['run']}"


def prep(a):
    name, m = a
    f = W / name / f"z_{m}.npz"
    if f.exists(): return m, "there"
    t0 = time.time(); tr, te = split(name); fams = c.MEMBERS[m]
    F, V, n, mu, C = {}, {}, 0, 0.0, 0.0
    for s in tr + te:
        x, v, _ = c.read(s, fams)
        e = c.eeg_inputs(x, v, fams)
        if s in tr: q = e[v]; n += len(q); mu = mu + q.sum(0); C = C + q.T @ q
        F[key(s)], V[key(s)] = e.astype(np.float32), v
    mu = mu / n; C = C / n - np.outer(mu, mu)
    lam, U = c.eigsh(C, k=40, which="LA", tol=1e-9, v0=np.ones(len(C)))
    o = np.argsort(-lam); lam, U = lam[o], U[:, o]
    out = {k: (c.scale_run((x.astype(np.float64) - mu) @ U, lam) * np.sqrt(lam / lam[0])).astype(np.float32) for k, x in F.items()}
    f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, lam=lam, **out)
    return m, round(time.time() - t0)


def common(name):
    """what does not depend on the member: targets, alertness, rows, both sets of beats turned into H"""
    tr, te = split(name); B = c.lag_functions(); Y, A, row, X = {}, {}, {}, {"saved": {}, "own": {}}
    for s in tr + te:
        x, v, y = c.read(s, ()); k = key(s)
        row[k] = c.rows(s, len(v), len(y)); Y[k] = c.zs(y[c.FIRST:]); A[k] = c.alertness(x, v)[np.maximum(row[k] - 1, 0)]
        for w, d in (("saved", c.EV / "heart"), ("own", c.OUT / "beats")):
            X[w][k] = c.hold(c.heart_numbers(np.load(d / s["set"] / f"{s['run']}.npz")["t"], len(v)))
    pool = np.concatenate([A[key(s)] for s in tr])
    A = {k: np.clip((a - pool.mean()) / pool.std(), -3, 3)[:, None] for k, a in A.items()}
    H, var = {}, {}
    for w in X:
        var[w] = c.heart_var([X[w][key(s)] for s in tr]); H[w] = {k: c.lagged(c.heart_z(x, var[w]), row[k], B) for k, x in X[w].items()}
    return dict(tr=[key(s) for s in tr], te=[key(s) for s in te], person={key(s): s["sub"] for s in tr + te}, Y=Y, A=A, row=row, H=H, var=var, B=B)


def eeg_maps(name, m, D):
    z = np.load(W / name / f"z_{m}.npz"); return {k: c.lagged(z[k].astype(np.float64), D["row"][k], D["B"]) for k in D["tr"] + D["te"]}


def run_one(D, X, lam, out, tag):
    tr, te, per = D["tr"], D["te"], D["person"]
    w, wo = c.fit_all({k: X[k] for k in tr}, {k: D["Y"][k] for k in tr}, {k: per[k] for k in tr}, lam)
    for k in te: out[f"te|{tag}|{k}"] = (X[k] @ w).astype(np.float32)
    for k in tr: out[f"in|{tag}|{k}"] = (X[k] @ wo[per[k]]).astype(np.float32)
    return w


def eeg(a):
    name, m, gs = a
    f = W / name / f"eeg_{m}.npz"
    if f.exists(): return m, "there"
    t0 = time.time(); D = common(name); G = eeg_maps(name, m, D); out = {}
    for g in gs:
        X = G if g == 0 else {k: np.hstack([G[k], np.sqrt(g) * D["A"][k] * G[k]]) for k in G}
        for l in c.LAMS: run_one(D, X, l, out, f"{g}_{l:.0f}")
    np.savez(f, **out); return m, round(time.time() - t0)


def inner_score(D, members, files, tag):
    """mean r over the training people, each predicted without them, for the average of the members"""
    P = {k: np.mean([files[m][f"in|{tag}|{k}"].astype(np.float64) for m in members], 0) for k in D["tr"]}
    return float(np.mean(list(c.per_person({k: c.corr(P[k], D["Y"][k]) for k in P}, D["person"]).values())))


def pick(name, members):
    D = common(name); Z = {m: np.load(W / name / f"eeg_{m}.npz") for m in members}
    tags = sorted({k.split("|")[1] for k in Z[members[0]].files}, key=lambda t: [float(x) for x in t.split("_")])
    sc = {t: inner_score(D, members, Z, t) for t in tags}; zero = {t: v for t, v in sc.items() if float(t.split("_")[0]) == 0}
    p = dict(full=max(sc, key=sc.get), g0=max(zero, key=zero.get), inner=sc, members=members)
    (W / name / f"pick_{len(members)}.json").write_text(json.dumps(p, indent=1)); print("picked", p["full"], "and with g = 0", p["g0"], {t: round(v, 4) for t, v in sc.items()})


def heart(a):
    name, m, M = a
    f = W / name / f"heart{M}_{m}.npz"
    if f.exists(): return m, "there"
    t0 = time.time(); D = common(name); G = eeg_maps(name, m, D); p = json.loads((W / name / f"pick_{M}.json").read_text()); out = {}
    for t in dict.fromkeys((p["full"], p["g0"])):
        g, l = (float(x) for x in t.split("_"))
        E = G if g == 0 else {k: np.hstack([G[k], np.sqrt(g) * D["A"][k] * G[k]]) for k in G}
        for w in ("saved", "own"):
            for h in c.HS:
                X = {k: np.hstack([E[k], np.sqrt(h) * D["H"][w][k]]) for k in E}
                b = run_one(D, X, l, out, f"{w}_{t}_{h:.0f}")
                if w == "saved":                  # the heart of every other test person, same weights
                    n = E[D["te"][0]].shape[1]
                    for k in D["te"]:
                        o = [D["H"][w][j] for j in D["te"] if D["person"][j] != D["person"][k] and len(D["H"][w][j]) == len(E[k])]
                        out[f"ot|{w}_{t}_{h:.0f}|{k}"] = np.stack([E[k] @ b[:n] + np.sqrt(h) * x @ b[n:] for x in o]).astype(np.float32)
    np.savez(f, **out); return m, round(time.time() - t0)


def lock(name, members):
    M = len(members); D = common(name); p = json.loads((W / name / f"pick_{M}.json").read_text()); Z = {m: np.load(W / name / f"heart{M}_{m}.npz") for m in members}; E = {m: np.load(W / name / f"eeg_{m}.npz") for m in members}
    out, info = {}, dict(pick={k: p[k] for k in ("full", "g0")}, h={}, inner={}, heart_var={w: [float(x) for x in v] for w, v in D["var"].items()})
    for v in dict.fromkeys(("full", "g0")):
        t = p[v]
        for k in D["te"]:
            out[f"eeg_{v}|{k}"] = np.mean([E[m][f"te|{t}|{k}"] for m in members], 0)
            for m in members: out[f"eeg_{v}_{m}|{k}"] = E[m][f"te|{t}|{k}"]
        for w in ("saved", "own"):
            sc = {h: inner_score(D, members, Z, f"{w}_{t}_{h:.0f}") for h in c.HS}; h = max(sc, key=sc.get); info["h"][f"{v}_{w}"] = h; info["inner"][f"{v}_{w}"] = {"no heart": inner_score(D, members, E, t), **{f"{x:.0f}": y for x, y in sc.items()}}
            for k in D["te"]:
                out[f"both_{v}_{w}|{k}"] = np.mean([Z[m][f"te|{w}_{t}_{h:.0f}|{k}"] for m in members], 0)
                for m in members: out[f"both_{v}_{w}_{m}|{k}"] = Z[m][f"te|{w}_{t}_{h:.0f}|{k}"]
                if w == "saved": out[f"other_{v}|{k}"] = np.mean([Z[m][f"ot|{w}_{t}_{h:.0f}|{k}"] for m in members], 0)
    f = c.OUT / f"mine_{name}_{M}.npz"; np.savez(f, **out)
    info["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest(); info["written"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    (c.OUT / f"mine_{name}_{M}.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    name, stage, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); ms = list(c.MEMBERS) if len(sys.argv) < 5 or sys.argv[4] == "all" else sys.argv[4].split(",")
    t = time.time()
    if stage in ("pick", "lock"): (pick if stage == "pick" else lock)(name, ms)
    else:
        jobs = [(name, m) + (() if stage == "prep" else (c.GS if name == "nb5" or "allg" in sys.argv else (0.0,),) if stage == "eeg" else (len(ms),)) for m in ms]
        with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
            for x in pool.imap_unordered({"prep": prep, "eeg": eeg, "heart": heart}[stage], jobs): print(stage, *x, flush=True)
    print(f"DONE {name} {stage} {time.time() - t:.0f} s", flush=True)
