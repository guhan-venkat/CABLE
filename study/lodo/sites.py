"""Part L3: are more sites worth more than more people? The same number of training people, from one, three or five sites, always tested on a site that is not among them.
    python sites.py run OUT PROCS SETS          SETS joined by +; OUT holds in/maps as made by lodo.py prep
    python sites.py score OUT SETS OUT.json [LODO_OUT]
Every set is left out once. N = 15 people train: all from one of the other sets (every other set, two draws), five from each of three, or three from each of five (ten draws each). Linear estimator on the maps of CABLE's first member,
lambda picked inside the training people, exactly as `est` in lodo.py. Score: r per scan and signal, mean of seven, scans averaged inside a person, then all draws of one kind averaged inside a test person; people are the units."""
import sys; from lodo import *
N, KIND = 15, (1, 3, 5)
def plan(I, sets):
    P = sorted(set(I.sub)); of = {d: [p for p in P if p.startswith(d + ":")] for d in sets}; out = {}
    for t, T in enumerate(sets):
        others = [d for d in sets if d != T]
        for k in KIND:
            for i in range(10):
                rng = np.random.default_rng([t, k, i]); S = [others[i % 5]] if k == 1 else list(rng.choice(others, k, replace=False)); out[f"{T}.k{k}.{i}"] = (T, sorted(p for d in S for p in rng.choice(of[d], N // k, replace=False)))
    return out
def fit(a):
    out, sets, sp, T, who = a; f = Path(out) / "pred/sites" / f"{sp}.npz"
    if f.exists(): return sp, 0
    t0 = time.time(); I = Inputs(out, "maps", sets); tr, te = [i for i, q in enumerate(I.sub) if q in who], [i for i, d in enumerate(I.set) if d == T]; X = I.design(tr, tr + te); P, info = swap.linear(X, I.Y, I.sub, tr, te, swap.LAMS["maps"], .3)
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp.npz"); np.savez(tmp, **{I.name[i]: np.asarray(x, np.float32) for i, x in P.items()}); os.replace(tmp, f); f.with_suffix(".json").write_text(json.dumps(dict(info, people=who, runs=len(tr)))); return sp, round(time.time() - t0)
if __name__ == "__main__":
    import multiprocessing as mp
    if sys.argv[1] == "run":
        out, sets = sys.argv[2], sys.argv[4].split("+"); S = plan(Inputs(out, "maps", sets), sets); print(len(S), "fits", flush=True)
        with mp.get_context("spawn").Pool(int(sys.argv[3]), maxtasksperchild=4) as pool:
            for x in pool.imap_unordered(fit, [(out, sets, s, T, who) for s, (T, who) in S.items()]): print(x, flush=True)
        print("SITES_DONE", flush=True)
    else:
        from scipy.stats import t as tdist
        out, sets = Path(sys.argv[2]), sys.argv[3].split("+"); rng = np.random.default_rng(0); I = Inputs(out, "maps", sets); Y = dict(zip(I.name, I.Y)); sub = dict(zip(I.name, I.sub)); U = sorted(set(I.sub)); D = np.array([u.split(":")[0] for u in U])
        def per(files):
            o = {}
            for f in files:
                z = np.load(f); q = {}; [q.setdefault(sub[n], []).append(corr(z[n].astype(float), Y[n]).mean()) for n in z.files]; [o.setdefault(u, []).append(np.mean(v)) for u, v in q.items()]
            return o
        R = {k: per(sorted((out / "pred/sites").glob(f"*.k{k}.*.npz"))) for k in KIND}; M = {k: np.array([np.mean(v[u]) for u in U]) for k, v in R.items()}; L = {}
        for base in [out] + [Path(p) for p in sys.argv[5:6]]: [L.setdefault(u, np.mean(v)) for u, v in per(sorted((base / "pred/lodo/maps_est").glob("*.npz"))).items()]
        if len(L) == len(U): M["all"] = np.array([L[u] for u in U])
        def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); f = np.concatenate([(rng.choice([-1., 1.], (5000, len(d))) * d).mean(1) for _ in range(20)]); return dict(mean=float(d.mean()), low=float(d.mean() - h), high=float(d.mean() + h), up=int((d > 0).sum()), n=len(d), p=float((1 + (abs(f) >= abs(d.mean()) - 1e-12).sum()) / (len(f) + 1)))
        res = dict(people=U, r={str(k): v.round(5).tolist() for k, v in M.items()}, tests={}, single={})
        for k, v in M.items(): print(f"{'every person of the other sets' if k == 'all' else f'{N} people from {k} site(s)':34s} {v.mean():.4f}   " + "  ".join(f"{d} {v[D == d].mean():.3f}" for d in sets))
        for a, b in ((5, 1), (3, 1), (5, 3)) + ((("all", 5),) if "all" in M else ()): c = res["tests"][f"{a}-{b}"] = ci(M[a] - M[b]); print(f"{a} minus {b}: {c}   " + "  ".join(f"{d} {(M[a] - M[b])[D == d].mean():+.3f}" for d in sets))
        for T in sets:
            others = [d for d in sets if d != T]
            for j, d in enumerate(others): q = per([out / "pred/sites" / f"{T}.k1.{i}.npz" for i in (j, j + 5)]); res["single"][f"{d}>{T}"] = float(np.mean([np.mean(q[u]) for u in U if u.startswith(T + ":")]))
            print(f"tested on {T}: one site " + "  ".join(f"{d} {res['single'][f'{d}>{T}']:.3f}" for d in others) + f"  | five sites {M[5][D == T].mean():.3f}")
        json.dump(res, open(sys.argv[4], "w"))
