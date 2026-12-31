"""Exploratory, after the result: does it depend on the prior variance t2 of the personal weights? The protocol used .001; the project moved to .002 later (chosen on its development people, not on NATVIEW).
    python prior_check.py run POP OUT PROCS T2,T2,...        python prior_check.py score OUT LOCKED_CAL OUT.json
Same code as nat_model.cal (its functions are imported), only the arms day, sham, same and daym; the population step is done once for all values of t2."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import nat_model as M, fill, runs as N
from cablea import MEM, ALL, FIRST, zs, vols, lag_basis, alertness, design
def cal(a):
    m, pop, out, T2 = a; M.patch(); cfg = MEM[m]; sp_ = M.nat_splits("", M.nat_runs("natview", ["cf2"]), "tv"); todo = {s: v for s, v in sp_.items() if not (Path(out) / "parts" / f"{s}__{m}.npz").exists()}; t0 = time.time()
    if not todo: return m, 0
    runs = M.nat_runs("natview", cfg["fams"]); F = [M.featurize32(r, cfg) for r in runs]; Bl = lag_basis(); n = [int(r["valid"].sum()) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]; subs, names, A, VR = [r["sub"] for r in runs], [r["run"] for r in runs], [alertness(r) for r in runs], [vols(r, 2.1) for r in runs]
    Yf = [r["Ynb"][FIRST:].astype(np.float64) for r in runs]; Y = [zs(y) for y in Yf]; ix = {q: i for i, q in enumerate(names)}
    for sp, (tr, te) in todo.items():
        pk = json.loads(str(np.load(Path(pop) / f"{sp}.npz")["picked"])); g, lam = pk["g"], pk["lam"]; G, st = design(F, runs, n, mm, A, VR, tr, te, Bl); X = {i: np.c_[G[i], np.sqrt(g) * st[i] * G[i]] if g else G[i] for i in tr + te}
        w, C, res = fill.population(X, Y, subs, tr, lam); Se = fill.acov([res[i] for i in tr]); mu = {i: X[i] @ w for i in te}; people = sorted({subs[i] for i in te}); P = {f"pop|{names[i]}": mu[i] for i in te}; rho = fill.VAR[0][0]
        for t2 in T2:
            Rk = np.linalg.cholesky(t2 * (C + rho * np.eye(len(C)))); U = {i: X[i] @ Rk for i in te}
            def known(i, k=None): y = Yf[i]; v = np.arange(len(y))[:k]; y = y[v]; return (i, v, mu[i][v], U[i][v], (y - y.mean(0)) / (y.std(0) + 1e-9))
            def put(arm, tests, given):
                assert not {k[0] for k in given} & set(tests); m_ = [mu[i] for i in tests]; q = fill.krige(given, ("new", np.arange(sum(map(len, m_))), np.concatenate(m_), np.concatenate([U[i] for i in tests])), Se); o = np.cumsum([0] + [len(x) for x in m_])
                for i, s, e in zip(tests, o, o[1:]): P[f"{arm} {t2:g}|{names[i]}"] = q[s:e]
            for p in people:
                for td in (1, 0):
                    K = M.known_sets(p, td, names); q2 = people[(people.index(p) + 1) % len(people)]; groups = {}
                    for i, k in K.items():
                        groups.setdefault(("day", tuple(k["day"])), []).append(ix[i]); groups.setdefault(("same", tuple(k["same"]), tuple(k["day"])), []).append(ix[i])
                        groups.setdefault(("sham", tuple(j for j in names if N.person(j) == q2 and N.session(j) == M.days(q2)[1 - td] and M.allowed(i, j, M.film))), []).append(ix[i])
                    for key, T in groups.items():
                        J = [ix[j] for j in key[1]]
                        if key[0] == "same": J2 = [ix[j] for j in key[2]]; a_, b_ = sum(len(Yf[j]) for j in J), sum(len(Yf[j]) for j in J2); f = min(a_, b_); cut = lambda L, tot: [known(j, int(round(len(Yf[j]) * f / tot))) for j in L]; put("same", T, cut(J, a_)); put("daym", T, cut(J2, b_))
                        else: put(key[0], T, [known(j) for j in J])
        q = Path(out) / "parts" / f"{sp}__{m}.npz"; q.parent.mkdir(parents=True, exist_ok=True); tmp = q.with_suffix(".tmp.npz"); np.savez(tmp, **{k: np.asarray(v, np.float32) for k, v in P.items()}); os.replace(tmp, q); print(m, sp, round(time.time() - t0), "s", flush=True)
    return m, round(time.time() - t0)
def score(out, cal_, js):
    import score_twoday as S, re
    U, P0, Y = S.load(cal_); parts = {}; o = {}
    for f in sorted((Path(out) / "parts").glob("nat?__m??.npz")): s, m = f.stem.split("__"); parts.setdefault(s, {})[m] = np.load(f)
    ms = sorted(set.intersection(*[set(v) for v in parts.values()])); P = {}
    for s, v in parts.items():
        for k in v[ms[0]].files: a, n = k.split("|"); P.setdefault(a, {})[n] = np.mean([v[m][k] for m in ms], 0).astype(float)
    ref = {}                                                                 # the locked arms with the same members
    for s in parts:
        L = [np.load(Path(cal_) / "parts" / f"{s}__{m}.npz") for m in ms]
        for a in ("pop", "day", "sham", "same", "daym"):
            for k in L[0].files:
                if k.startswith(a + "|"): ref.setdefault(a + ("" if a == "pop" else " 0.001"), {})[k.split("|")[1]] = np.mean([z[k] for z in L], 0).astype(float)
    same = max(float(np.abs(ref["pop"][n] - P["pop"][n]).max()) for n in P["pop"]); P.update({a: v for a, v in ref.items() if a != "pop"}); T = S.Table(U, P, Y); t2 = sorted({a.split()[1] for a in P if " " in a}, key=float); o = dict(members=ms, largest_difference_of_the_population_arm=same)
    for t in t2:
        for d, tag in ((1, "day 2"), (0, "day 1"), (None, "both directions")):
            for x, y in ((f"day {t}", "pop"), (f"sham {t}", "pop"), (f"day {t}", f"sham {t}"), (f"same {t}", "pop"), (f"daym {t}", "pop"), (f"same {t}", f"daym {t}")): v = T.compare(x, y, d); o.setdefault(t, {}).setdefault(tag, {})[f"{x.split()[0]} - {y.split()[0]}"] = v
        for tag, b in o[t].items(): print("t2", t, tag, " | ".join(f"{k} {v['a']:.4f} {v['diff'][0]:+.4f} [{v['diff'][1]:+.4f}, {v['diff'][2]:+.4f}] p {v['p']:.5f} {v['better']}" for k, v in b.items()))
    print("members", ms, "population arm differs by", same); json.dump(o, open(js, "w"), indent=1)
if __name__ == "__main__":
    import multiprocessing as mp
    if sys.argv[1] == "score": score(*sys.argv[2:5])
    else:
        pop, out, procs, T2 = sys.argv[2], sys.argv[3], int(sys.argv[4]), [float(x) for x in sys.argv[5].split(",")]; order = ["m05", "m11", "m07", "m01", "m04", "m09", "m02", "m03", "m06", "m08", "m10", "m12"]
        with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
            for x in pool.imap_unordered(cal, [(m, pop, out, T2) for m in order]): print(x, flush=True)
        print("DONE", flush=True)
