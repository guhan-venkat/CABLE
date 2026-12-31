"""CABLE on NATVIEW: the unchanged population model of cablea.py and the unchanged calibration mathematics of fill.py on a new set. (frozen/ holds copies of ../model/cablea.py and
../model/fill.py as they were on 12/29 05:06 UTC, because they were still being worked on.)

    python nat_model.py pop OUT PROCS [splits|all] [members|all]             population model, one fold of two-day people left out at a time (cablea.member_job, cablea.combine)
    python nat_model.py cal POP OUT PROCS [splits|all] [members|all]         the arms of PROTOCOL_twoday.md for the left-out people
Environment: NOISE=1 replaces all fMRI by noise (timing and leak tests before the lock); ROTATE=1 turns the fMRI of every scan by half its length against the EEG (sanity check).

The new set comes in through runs_of and splits_of, replaced in every worker. One change for memory only: features are kept as 32-bit numbers and the raw copies are freed.

Arms (P[arm|run], volumes 12 on, seven signals). D = the person's runs of the other day, without those of the same film or stimulus (rest with rest is allowed)
  pop       population model                                        day      + D known (the primary arm)
  daylen    as day, but the other excerpt of Despicable Me counts as a different film
  sham      + D of the next person of the fold                      own      D without the population model (prior variance .003)
  shift     + D with its fMRI turned by half a run against the EEG
  same      + the other runs of the SAME day, again without the same film; as many volumes as daym       daym     + D, as many volumes as same (every run of the larger set is cut to its first part)
  rest      + only the resting run of the other day (test: the resting run)
  day5 day10 day20   + only the first 5, 10, 20 minutes of D, in the order of recording"""
import json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; os.environ.setdefault("EVIDENCE", "/data/nat")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "3")
sys.path[:0] = [str(HERE), str(HERE / "frozen"), str(HERE.parents[1] / "experiments/bridge009"), str(HERE.parent / "fair/stub")]
import numpy as np
import cablea, fill, runs as N
from cablea import MEM, ALL, FIRST, CFG, zs, vols, lag_basis, alertness, design
CACHE = Path(os.environ.get("NAT_CACHE_DIR", "/data/nat/cache3")); USED = Path(os.environ.get("NAT_USED", HERE / "runs_used.json")); MINUTES, OWN, NFOLD = (5, 10, 20), 3e-3, int(os.environ.get("NAT_FOLDS", 6))
used = lambda: json.loads(USED.read_text())
days = lambda q: used()["days"][q]                                            # person -> [session of day 1, session of day 2]
def nat_runs(set_, fams):
    R = cablea.ext(CACHE, fams, names=set(used()["runs"])); assert len(R) == len(used()["runs"]), (len(R), len(used()["runs"]))
    for k, r in enumerate(R):
        if os.environ.get("NOISE"): from scipy.ndimage import gaussian_filter1d; r["Ynb"] = gaussian_filter1d(np.random.default_rng(k).normal(size=r["Ynb"].shape), 2., axis=0)
        if os.environ.get("ROTATE"): r["Ynb"] = np.r_[r["Ynb"][:FIRST], np.roll(r["Ynb"][FIRST:], (len(r["Ynb"]) - FIRST) // 2, axis=0)]
    return R
def nat_splits(set_, runs, val):
    T = sorted(used()["days"]); subs = [r["sub"] for r in runs]; return {f"nat{k}": ([i for i, s in enumerate(subs) if s not in T[k::NFOLD]], [i for i, s in enumerate(subs) if s in T[k::NFOLD]]) for k in range(NFOLD) if T[k::NFOLD]}
_featurize = cablea.b9lib.featurize
def featurize32(r, cfg):
    x = _featurize(r, cfg).astype(np.float32)
    for f in cfg["fams"]: r.pop(f, None)
    return x
def patch():
    for m in (cablea, fill): m.runs_of, m.splits_of = nat_runs, nat_splits
    cablea.b9lib.featurize = featurize32
def member(a): patch(); return cablea.member_job(a)
def merge(a): patch(); return cablea.combine(a)

film = lambda n: "dm" if N.stim(n) in ("dme", "dmh") else N.stim(n)           # the two excerpts of Despicable Me (English, Hungarian) count as one film
allowed = lambda i, j, f: j != i and (N.stim(i) == "rest" or f(i) != f(j))      # may run j be known when run i is predicted?
def known_sets(person, test_day, names):
    """for every test run of the person: which runs are known under every arm. Pure bookkeeping: names in, names out"""
    d = days(person); a, b = d[1 - test_day], d[test_day]; other = [n for n in names if N.person(n) == person and N.session(n) == a]; same = [n for n in names if N.person(n) == person and N.session(n) == b]; out = {}
    for i in same: out[i] = dict(day=[j for j in other if allowed(i, j, film)], daylen=[j for j in other if allowed(i, j, N.stim)], same=[j for j in same if allowed(i, j, film)], rest=[j for j in other if N.stim(i) == "rest" and N.stim(j) == "rest"])
    return out
def cal(a):
    m, only, pop, out = a; patch(); cfg = MEM[m]; runs = nat_runs("natview", cfg["fams"]); t0 = time.time(); todo = {s: v for s, v in nat_splits("", runs, "tv").items() if (not only or s in only) and not (Path(out) / "parts" / f"{s}__{m}.npz").exists()}
    if not todo: return m, 0
    F = [featurize32(r, cfg) for r in runs]; Bl = lag_basis(); n = [int(r["valid"].sum()) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]; subs, names, A, VR = [r["sub"] for r in runs], [r["run"] for r in runs], [alertness(r) for r in runs], [vols(r, 2.1) for r in runs]
    Yf = [r["Ynb"][FIRST:].astype(np.float64) for r in runs]; Y = [zs(y) for y in Yf]; ix = {q: i for i, q in enumerate(names)}
    for sp, (tr, te) in todo.items():
        pk = json.loads(str(np.load(Path(pop) / f"{sp}.npz")["picked"])); g, lam = pk["g"], pk["lam"]; G, st = design(F, runs, n, mm, A, VR, tr, te, Bl); X = {i: np.c_[G[i], np.sqrt(g) * st[i] * G[i]] if g else G[i] for i in tr + te}
        w, C, res = fill.population(X, Y, subs, tr, lam); Se = fill.acov([res[i] for i in tr]); (rho, t2), = fill.VAR; Rk = np.linalg.cholesky(t2 * (C + rho * np.eye(len(C)))); mu = {i: X[i] @ w for i in te}; U = {i: X[i] @ Rk for i in te}; people = sorted({subs[i] for i in te}); P = {f"pop|{names[i]}": mu[i] for i in te}
        def known(i, k=None, own=None, turn=False):                          # the first k volumes of scan i, standardised on themselves (as in fill.job)
            y = Yf[i] if not turn else np.roll(Yf[i], len(Yf[i]) // 2, axis=0); v = np.arange(len(y))[:k]; y = y[v]; y = (y - y.mean(0)) / (y.std(0) + 1e-9); return (i, v, mu[i][v], U[i][v], y) if own is None else (i, v, 0 * mu[i][v], X[i][v] * np.sqrt(own), y)
        def put(arm, tests, given, own=None):                                 # one conditional mean for all test runs that share the known runs; they are other scans, so only the weights connect them
            assert not {k[0] for k in given} & set(tests); M = [0 * mu[i] if own else mu[i] for i in tests]; V = [X[i] * np.sqrt(own) if own else U[i] for i in tests]; q = fill.krige(given, ("new", np.arange(sum(map(len, M))), np.concatenate(M), np.concatenate(V)), Se); o = np.cumsum([0] + [len(x) for x in M])
            for i, s, e in zip(tests, o, o[1:]): P[f"{arm}|{names[i]}"] = q[s:e]
        for p in people:
            for td in (1, 0):                                                 # day 2 predicted (primary), then day 1 (reverse)
                K = known_sets(p, td, names); q2 = people[(people.index(p) + 1) % len(people)]; groups = {}
                for i, k in K.items():
                    for arm in ("day", "daylen", "rest"):
                        if k[arm]: groups.setdefault((arm, tuple(k[arm])), []).append(ix[i])
                    if k["same"] and k["day"]: groups.setdefault(("same", tuple(k["same"]), tuple(k["day"])), []).append(ix[i])
                    theirs = tuple(j for j in names if q2 != p and N.person(j) == q2 and N.session(j) == days(q2)[1 - td] and allowed(i, j, film))
                    if theirs: groups.setdefault(("sham", theirs), []).append(ix[i])
                for key, T in groups.items():
                    arm, J = key[0], [ix[j] for j in key[1]]
                    if arm == "same":
                        J2 = [ix[j] for j in key[2]]; a_, b_ = sum(len(Yf[j]) for j in J), sum(len(Yf[j]) for j in J2); f = min(a_, b_); cut = lambda L, tot: [known(j, int(round(len(Yf[j]) * f / tot))) for j in L]
                        put("same", T, cut(J, a_)); put("daym", T, cut(J2, b_))
                    else: put(arm, T, [known(j) for j in J])
                    if arm == "day":
                        for mi in MINUTES:
                            left, L = int(round(mi * 60 / 2.1)), []
                            for j in sorted(J, key=lambda j: N.start(names[j])):
                                if left >= 10: L.append((j, min(left, len(Yf[j])))); left -= L[-1][1]
                            put(f"day{mi}", T, [known(j, k) for j, k in L])
                    if arm == "day": put("own", T, [known(j, None, OWN) for j in J], OWN); put("shift", T, [known(j, None, None, True) for j in J])
        q = Path(out) / "parts" / f"{sp}__{m}.npz"; q.parent.mkdir(parents=True, exist_ok=True); tmp = q.with_suffix(".tmp.npz"); np.savez(tmp, **{k: np.asarray(v, np.float32) for k, v in P.items()}); os.replace(tmp, q)
    return m, round(time.time() - t0)
if __name__ == "__main__":
    import multiprocessing as mp
    patch(); what = sys.argv[1]; k = 3 if what == "pop" else 4; pop = sys.argv[2]; out, procs = sys.argv[k - 1], int(sys.argv[k]); only = None if len(sys.argv) < k + 2 or sys.argv[k + 1] == "all" else sys.argv[k + 1].split(","); ms = ALL if len(sys.argv) < k + 3 or sys.argv[k + 2] == "all" else sys.argv[k + 2].split(",")
    t = time.time(); R = nat_runs("natview", ["cf2"]); sps = [s for s in nat_splits("", R, "tv") if not only or s in only]; Y = {r["run"]: zs(r["Ynb"][FIRST:].astype(np.float64)) for r in R}; print(what, len(R), "runs", len({r["sub"] for r in R}), "people", len(sps), "folds", len(ms), "members", {q: os.environ.get(q) for q in ("NOISE", "ROTATE", "OMP_NUM_THREADS")}, fill.VAR, flush=True); del R
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        if what == "pop":
            for x in pool.imap_unordered(member, [("natview", "tv", m, only, out) for m in ms]): print(x, round(time.time() - t), flush=True)
            for x in pool.imap_unordered(merge, [("natview", "tv", s, ms, out, Y) for s in sps]): print("picked", *x[:3], flush=True)      # the inner scores of the training people are saved, not printed
        else:
            for x in pool.imap_unordered(cal, [(m, only, pop, out) for m in ms]): print(x, round(time.time() - t), flush=True)
            for s in sps: Z = [np.load(Path(out) / "parts" / f"{s}__{m}.npz") for m in ms]; np.savez(Path(out) / f"{s}.npz", **{q: np.mean([z[q] for z in Z], 0) for q in Z[0].files})
    print("DONE", what, round(time.time() - t), "s", flush=True)
