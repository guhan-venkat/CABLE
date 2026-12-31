"""Personal CABLE: exact update of the population model with some of a person's own fMRI.

    python personal.py SET POPDIR OUTDIR PROCS [splits: all or a,b,c] [members: all or m01,...] [val: tv|to]

Same sets, splits, components and settings as cablea.py; g and the penalty are the ones cablea.py picked on the training people (POPDIR/{split}.npz). A person's weights are the population weights w plus an own
deviation d with variance rho (.3, the value of the population model). Before any own fMRI: weights w_hat, uncertainty C = cov(w_hat) + rho I. After own scans or minutes (x, y): (x'x/lam + C^-1)^-1 (x'y/lam + C^-1 w_hat).
Scenarios, for every scan of a test person (predictions of the whole scan are saved, volumes 12 on; the scorer keeps only volumes after the calibration part):
  pop          no own fMRI
  first|m      the first m minutes of the same scan (from volume 12)
  other|k      the person's next k other scans of the same kind (rest for rest, sleep for sleep)
  rest         all their rest scans, for sleep scans
  own|...      the same own data without the population model      sham|...   the same amount of another test person's data, in place of their own"""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from cablea import *
MINUTES = [1, 2, 3, 5, 8, 11]; KS = [1, 2, 3, 5]
def job(a):
    set_, val, m, only, pop, out = a; cfg = MEM[m]; runs = runs_of(set_, cfg["fams"]); tr_s = runs[0]["tr"]; assert all(r["tr"] == tr_s for r in runs); F = [b9lib.featurize(r, cfg) for r in runs]; Bl = lag_basis(); t0 = time.time(); sol = np.linalg.solve
    n = [int(r["valid"].sum()) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]; subs = [r["sub"] for r in runs]; names = [r["run"] for r in runs]; A = [alertness(r) for r in runs]; VR = [vols(r, tr_s) for r in runs]; Yr = [r["Ynb"][v].astype(np.float64) for r, (v, _) in zip(runs, VR)]; Y = [zs(y) for y in Yr]
    for sp, (tr, te) in splits_of(set_, runs, val).items():
        p = Path(out) / "parts" / f"{sp}__{m}.npz"
        if (only and sp not in only) or p.exists(): continue
        pk = json.loads(str(np.load(Path(pop) / f"{sp}.npz")["picked"])); g, lam, rho = pk["g"], pk["lam"], CFG["rho"]; G, st = design(F, runs, n, mm, A, VR, tr, te, Bl); X = {i: np.c_[G[i], np.sqrt(g) * st[i] * G[i]] if g else G[i] for i in tr + te}; d = X[tr[0]].shape[1]; E = np.eye(d); L, c = E.copy(), 0
        for q in sorted({subs[i] for i in tr}):
            x = np.concatenate([X[i] - X[i].mean(0) for i in tr if subs[i] == q]); S = x.T @ x; W = sol(lam * E + rho * S, np.c_[S, x.T @ np.concatenate([Y[i] for i in tr if subs[i] == q])]); L += W[:, :d]; c = c + W[:, d:]
        w = sol(L, c); Ci = np.linalg.inv(np.linalg.inv(L) + rho * E); Ci = (Ci + Ci.T) / 2; Cw = Ci @ w; P = {}; people = sorted({subs[i] for i in te}); kind = lambda i: names[i].startswith("sleep_")
        def data(parts):                                                    # parts: (scan, number of volumes or None); every part is centred and scaled on itself
            x = [X[i][:k] - X[i][:k].mean(0) for i, k in parts]; y = [zs(Yr[i][:k]) for i, k in parts]; x, y = np.concatenate(x), np.concatenate(y); return x.T @ x / lam, x.T @ y / lam
        def own_of(q, i, sc):                                               # own data of person q for scan i under a scenario
            same = [j for j in te if subs[j] == q and kind(j) == kind(i)]; a0 = same.index(i) if i in same else len(same) - 1; nxt = [same[(a0 + 1 + r) % len(same)] for r in range(len(same) - 1)] if i in same else same
            if sc[0] == "first": k = int(round(sc[1] * 60 / tr_s)); j = i if subs[i] == q else (same[0] if same else None); return [(j, k)] if j is not None and len(Yr[j]) >= k + 60 else None
            if sc[0] == "other": return [(j, None) for j in nxt[:sc[1]]] if len(nxt) >= sc[1] else None
            r = [j for j in te if subs[j] == q and not kind(j)]; return [(j, None) for j in r] if r and kind(i) else None
        for i in te:
            nm = names[i]; P[f"pop|{nm}"] = X[i] @ w; q2 = people[(people.index(subs[i]) + 1) % len(people)]
            for sc in [("first", v) for v in MINUTES] + [("other", k) for k in KS] + [("rest", 0)]:
                D = own_of(subs[i], i, sc)
                if D is None: continue
                tag = f"{sc[0]}{sc[1]}"; S, b = data(D); P[f"{tag}|{nm}"] = X[i] @ sol(S + Ci, b + Cw); P[f"own-{tag}|{nm}"] = X[i] @ sol(S + E, b)
                D = own_of(q2, i, sc) if q2 != subs[i] else None
                if D: S, b = data(D); P[f"sham-{tag}|{nm}"] = X[i] @ sol(S + Ci, b + Cw)
        p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, **{k: v.astype(np.float32) for k, v in P.items()}); os.replace(tmp, p)
    return m, round(time.time() - t0)
if __name__ == "__main__":
    import multiprocessing as mp
    set_, pop, out, procs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); only = None if len(sys.argv) < 6 or sys.argv[5] == "all" else sys.argv[5].split(","); ms = ALL if len(sys.argv) < 7 or sys.argv[6] == "all" else sys.argv[6].split(","); val = sys.argv[7] if len(sys.argv) > 7 else "tv"
    runs = runs_of(set_, ["cf2"]); sps = [s for s in splits_of(set_, runs, val) if not only or s in only]; chunks = [sps[i::max(1, procs // len(ms))] for i in range(max(1, procs // len(ms)))]
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(set_, val, m, c, pop, out) for c in chunks if c for m in ms]): print(x, flush=True)
    for s in sps: Z = [np.load(Path(out) / "parts" / f"{s}__{m}.npz") for m in ms]; np.savez(Path(out) / f"{s}.npz", **{k: np.mean([z[k] for z in Z], 0) for k in Z[0].files})
    print("DONE", set_, len(sps), "splits")
