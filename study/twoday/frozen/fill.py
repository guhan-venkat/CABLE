"""CABLE as an interpolator: one model for a new person with no, some, or surrounding fMRI.

    python fill.py SET POPDIR OUTDIR PROCS [splits: all or a,b] [members: all or m01,..] [val: tv|to]

Sets, splits, components, alertness and settings are those of cablea.py (g and the penalty as picked on the training people, POPDIR/{split}.npz).

Model for one signal of a new person:   y = scan mean + X theta + e
    theta ~ N(w, t2 (cov(w) + rho I))     w, cov(w): population weights and their uncertainty, from the training people
    e     ~ stationary noise              its autocovariance: residuals of every training person under the model fitted without them
Whatever fMRI of the person is known, the prediction is the exact conditional mean of the unknown volumes.

Tasks, for every scan of a test person
    pop          nothing known
    first|m      the first m minutes of the scan are known, the rest is predicted
    other|k      k other scans of the person are known          rest|0   all their rest scans are known, for a sleep scan
    gap|g        stretches of g volumes are hidden and rebuilt from the volumes around them (two passes, so every volume is hidden once)
    gapother|g   the same with up to three other scans of the person known too
    sparse|k     only every k-th volume is known
pop, first, other, rest work on the low-pass filtered signals that are scored. gap, gapother and sparse start from unfiltered volumes: the hidden ones are filled in,
then the completed scan is filtered, so nothing of a hidden volume can reach its neighbours through the filter.

Arms
    full   everything                         popn   population weights and noise model, no personal weights
    plain  no EEG (noise model only)          line   straight line between known volumes
    own    the person's fMRI and EEG without the training people (first, other, rest)
    sham   personal weights from another test person (first, other, rest); EEG of another scan (gap, sparse)
    cover  share of unknown volumes inside the 95% range the model gives, per signal"""
import json, os, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent)]
from cablea import *
from scipy.signal import butter, filtfilt

MINUTES, KS, GAPS, SPARSE = [1, 2, 3, 5, 8, 11], [1, 2, 3, 5], [2, 5, 10, 20, 40, 80], [2, 5, 10, 20]
NL, FREE = 90, 100.                                                          # longest lag of the noise autocovariance (volumes); variance of a scan's unknown mean
VAR = json.loads(os.environ.get("VARIANTS", "[[0.3, 1e-3]]"))                # (rho, t2): chosen on the 17 development people; more than one pair only there
OWN = json.loads(os.environ.get("OWN", "[3e-3]"))                            # prior variance of the arm "own", chosen on the same people
OFFLINE = int(os.environ.get("OFFLINE", "0"))                                # 1: EEG from after the volume is used too
TASKS = os.environ.get("TASKS", "first,other,rest,gap,gapother,sparse").split(",")
solve = np.linalg.solve

# ------------------------------------------------------------------------------------------------ noise model and conditional mean
def acov(res):
    """autocovariance of every signal, averaged over scans, tapered to NL volumes, made a valid covariance"""
    n = min(len(r) for r in res); c = np.zeros((n, res[0].shape[1]))
    for r in res: r = r - r.mean(0); c += np.fft.irfft(np.abs(np.fft.rfft(r, 2 * len(r), axis=0)) ** 2, axis=0)[:n] / len(r) / len(res)
    k = min(NL, n); c[:k] *= (1 - np.arange(k) / k)[:, None]; c[k:] = 0; out = []
    for x in c.T: s = np.fft.rfft(np.r_[x, 0, x[:0:-1]]).real; out.append(np.fft.irfft(np.maximum(s, 1e-4), 2 * n)[:n])
    return np.array(out)
def toep(c, a, b):
    c = np.r_[c, np.zeros(max(0, 1 + int(max(a.max(), b.max())) - len(c)))]; return c[np.abs(a[:, None] - b[None])]
def krige(given, new, S, sd=None):
    """conditional mean of the volumes in `new`.  given: list of (scan, volumes, prior mean, U with prior covariance U U', values); new: (scan, volumes, prior mean, U); S: noise autocovariance per signal.
    sd, if passed, receives the SD of the prediction error (meaningful when the scan itself is among the given ones)"""
    U = np.concatenate([g[3] for g in given]); Kg, Kn = U @ U.T, new[3] @ U.T; o = np.cumsum([0] + [len(g[1]) for g in given]); r = np.concatenate([g[4] - g[2] for g in given]); out = new[2].copy()
    for s in range(out.shape[1]):
        A, B = Kg.copy(), Kn.copy()
        for k, g in enumerate(given):
            q = slice(o[k], o[k + 1]); A[q, q] += toep(S[s], g[1], g[1]) + FREE
            if g[0] == new[0]: B[:, q] += toep(S[s], new[1], g[1]) + FREE
        f = cho_factor(A, lower=True, overwrite_a=True, check_finite=False); out[:, s] += B @ cho_solve(f, r[:, s], check_finite=False)
        if sd is not None: sd[:, s] = np.sqrt(np.maximum((new[3] ** 2).sum(1) + S[s][0] + FREE - (B * cho_solve(f, B.T, check_finite=False).T).sum(1), 1e-9))
    return out

# ------------------------------------------------------------------------------------------------ population model
def population(X, Y, subs, tr, lam):
    """weights w, cov(w) and the residuals of every training scan under the model fitted without that person"""
    d = X[tr[0]].shape[1]; E = np.eye(d); W = {}; people = sorted({subs[i] for i in tr})
    for q in people:
        x = np.concatenate([X[i] - X[i].mean(0) for i in tr if subs[i] == q]); y = np.concatenate([Y[i] for i in tr if subs[i] == q]); S = x.T @ x; W[q] = solve(lam * E + CFG["rho"] * S, np.c_[S, x.T @ y])
    L, c = E + sum(W[q][:, :d] for q in people), sum(W[q][:, d:] for q in people); w = solve(L, c); res = {}
    for q in people:
        v = solve(L - W[q][:, :d], c - W[q][:, d:])
        for i in tr:
            if subs[i] == q: p = X[i] @ v; res[i] = Y[i] - (p - p.mean(0))
    return w, np.linalg.inv((L + L.T) / 2), res
def design_offline(F, runs, n, mm, A, VR, tr, te, Bl):
    """like cablea.design, but components are scaled over the whole scan and lags run from 12 s after to 24 s before the volume"""
    N = sum(n[i] for i in tr); mu = sum(mm[i] for i in tr) / N; D0 = len(mu); C = np.zeros((D0, D0))
    for i in tr: x = F[i][runs[i]["valid"]]; C += x.T @ x
    C -= N * np.outer(mu, mu); lam_, V = eigsh(C, k=CFG["K"], which="LA", v0=np.ones(D0), tol=1e-7); o = np.argsort(-lam_); lam_, V = lam_[o] / N, V[:, o]
    l = np.arange(-15, CFG["L"] + 1); w, Q = np.linalg.eigh(np.exp(-.5 * ((l[:, None] - l[None]) * .8 / CFG["lagsd"]) ** 2)); k = w > w.max() * 1e-3; Bq = Q[:, k] * np.sqrt(w[k]); G = {}
    for i in tr + te:
        Z = (F[i] - mu) @ V; Z = np.clip((Z - Z.mean(0)) / (Z.std(0) + 1e-9), -3, 3) * np.sqrt(lam_ / lam_[0]); row = VR[i][1]
        G[i] = np.einsum("nlk,lb->nbk", np.stack([np.where(((row - q >= 0) & (row - q < len(Z)))[:, None], Z[np.clip(row - q, 0, len(Z) - 1)], 0) for q in l], 1), Bq).reshape(len(row), -1)
    a = np.concatenate([A[i][VR[i][1]] for i in tr]); return G, {i: np.clip((A[i][VR[i][1]] - a.mean()) / a.std(), -3, 3)[:, None] for i in tr + te}

# ------------------------------------------------------------------------------------------------ one member, all its splits
def job(a):
    set_, val, m, only, pop, out = a; cfg = MEM[m]; runs = runs_of(set_, cfg["fams"]); t0 = time.time()
    todo = {s: v for s, v in splits_of(set_, runs, val).items() if (not only or s in only) and not (Path(out) / "parts" / f"{s}__{m}.npz").exists()}
    if not todo: return m, 0
    tr_s = 2.0 if set_ in ("C4", "dgdev") else 2.1; F = [b9lib.featurize(r, cfg) for r in runs]; Bl = lag_basis(); n = [int(r["valid"].sum()) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]
    subs, names, A, VR = [r["sub"] for r in runs], [r["run"] for r in runs], [alertness(r) for r in runs], [vols(r, tr_s) for r in runs]; sleep = lambda i: names[i].startswith("sleep_")
    Yf = [r["Ynb"][FIRST:].astype(np.float64) for r in runs]; Yr = [r["Yraw"].astype(np.float64) if r.get("Yraw") is not None else None for r in runs]; raw = all(y is not None for y in Yr); nf = Yf[0].shape[1]
    Y = [np.c_[zs(f), zs(y[FIRST:])] if raw else zs(f) for f, y in zip(Yf, Yr)]; lp = butter(5, .15 / (.5 / tr_s), "low")          # columns: filtered signals, then unfiltered ones
    for sp, (tr, te) in todo.items():
        pk = json.loads(str(np.load(Path(pop) / f"{sp}.npz")["picked"])); g, lam = pk["g"], pk["lam"]; G, st = (design_offline if OFFLINE else design)(F, runs, n, mm, A, VR, tr, te, Bl); X = {i: np.c_[G[i], np.sqrt(g) * st[i] * G[i]] if g else G[i] for i in tr + te}
        w, C, res = population(X, Y, subs, tr, lam); mu = {i: X[i] @ w[:, :nf] for i in te}; Se = acov([res[i][:, :nf] for i in tr]); people = sorted({subs[i] for i in te}); P = {}
        if raw: mr = {i: X[i] @ w[:, nf:] for i in te}; Sr = acov([res[i][:, nf:] for i in tr]); S0 = acov([Y[i][:, nf:] for i in tr])
        for iv, (rho, t2) in enumerate(VAR):
            Rk = np.linalg.cholesky(t2 * (C + rho * np.eye(len(C)))); U = {i: X[i] @ Rk for i in te}; tag = f"{rho:g},{t2:g}"
            def known(i, v=None, own=None):                                  # filtered fMRI of scan i at volumes v, standardised on themselves; own: prior without training people
                v = np.arange(len(Yf[i])) if v is None else v; y = Yf[i][v]; y = (y - y.mean(0)) / (y.std(0) + 1e-9); return (i, v, mu[i][v], U[i][v], y) if own is None else (i, v, 0 * mu[i][v], X[i][v] * np.sqrt(own), y)
            def later(q, i): same = [j for j in te if subs[j] == q and sleep(j) == sleep(i)]; k = same.index(i) if i in same else len(same) - 1; return [same[(k + 1 + r) % len(same)] for r in range(len(same) - (i in same))]
            for ii, i in enumerate(te):
                nm, N, al = names[i], len(Yf[i]), np.arange(len(Yf[i])); P[f"pop|0|full|-|{nm}"] = mu[i]; q2 = people[(people.index(subs[i]) + 1) % len(people)]
                def put(t, amount, arm, tg, v, vol): z = np.full((N, v.shape[1]), np.nan); z[vol] = v; P[f"{t}|{amount}|{arm}|{tg}|{nm}"] = z
                if "first" in TASKS:
                    for mi in MINUTES:
                        k = int(round(mi * 60 / tr_s)); new = al[k:]
                        if N < k + 60: continue
                        e = np.zeros((len(new), nf)); kn = known(i, al[:k]); p = krige([kn], (i, new, mu[i][new], U[i][new]), Se, e); put("first", mi, "full", tag, p, new)
                        y = (Yf[i][new] - Yf[i][:k].mean(0)) / (Yf[i][:k].std(0) + 1e-9); P[f"first|{mi}|cover|{tag}|{nm}"] = (np.abs(y - p) < 1.96 * e).mean(0)
                        if iv == 0:
                            for ow in OWN: put("first", mi, "own", f"{ow:g}", krige([known(i, al[:k], ow)], (i, new, 0 * mu[i][new], X[i][new] * np.sqrt(ow)), Se), new)
                        j = [j for j in te if subs[j] == q2 and sleep(j) == sleep(i) and len(Yf[j]) >= k]
                        if q2 != subs[i] and j: put("first", mi, "sham", tag, krige([known(j[0], al[:k])], (i, new, mu[i][new], U[i][new]), Se), new)
                sc = [("other", k, later(subs[i], i)[:k], later(q2, i)[:k]) for k in KS] if "other" in TASKS else []
                if "rest" in TASKS and sleep(i): sc.append(("rest", 0, [j for j in te if subs[j] == subs[i] and not sleep(j)], [j for j in te if subs[j] == q2 and not sleep(j)]))
                for t, k, mine, theirs in sc:
                    if not mine or (t == "other" and len(mine) < k): continue
                    put(t, k, "full", tag, krige([known(j) for j in mine], (i, al, mu[i], U[i]), Se), al)
                    if iv == 0:
                        for ow in OWN: put(t, k, "own", f"{ow:g}", krige([known(j, None, ow) for j in mine], (i, al, 0 * mu[i], X[i] * np.sqrt(ow)), Se), al)
                    if q2 != subs[i] and len(theirs) >= max(1, k): put(t, k, "sham", tag, krige([known(j) for j in theirs], (i, al, mu[i], U[i]), Se), al)
                if not raw or not {"gap", "gapother", "sparse"} & set(TASKS): continue
                yr = Yr[i]; b0 = filtfilt(*lp, yr, axis=0)[FIRST:]; unit = np.array([np.polyfit(b0[:, s], Yf[i][:, s], 1) for s in range(nf)])      # only to give predictions in the units of the target; r does not depend on it
                j2 = tr[(5 * ii + 2) % len(tr)]; Xs = np.resize(X[j2], X[i].shape); shams = (Xs @ w[:, nf:], Xs @ Rk); Z = np.zeros((N, 1)); mine = [(j, np.arange(len(Yf[j])), mr[j], U[j], zs(Yr[j][FIRST:])) for j in later(subs[i], i)[:3]]
                def rebuild(O, M, arms):
                    """unfiltered volumes O known, M hidden: fill M, filter the completed scan, return M"""
                    y = yr[FIRST:][O]; c, s = y.mean(0), y.std(0) + 1e-9; y = (y - c) / s; r = {}
                    for arm in arms:
                        e = np.zeros((len(M), nf)) if arm == "full" else None
                        if arm in ("full", "other"): h = krige([(i, O, mr[i][O], U[i][O], y)] + (mine if arm == "other" else []), (i, M, mr[i][M], U[i][M]), Sr, e)
                        elif arm == "popn": h = krige([(i, O, mr[i][O], Z[O], y)], (i, M, mr[i][M], Z[M]), Sr)
                        elif arm == "plain": h = krige([(i, O, 0 * mr[i][O], Z[O], y)], (i, M, 0 * mr[i][M], Z[M]), S0)
                        elif arm == "sham": h = krige([(i, O, shams[0][O], shams[1][O], y)], (i, M, shams[0][M], shams[1][M]), Sr)
                        elif arm == "line": h = np.stack([np.interp(M, O, y[:, q]) for q in range(nf)], 1)
                        if arm == "full": r["cover"] = (np.abs((yr[FIRST:][M] - c) / s - h) < 1.96 * e).mean(0)
                        x = np.zeros((N, nf)); x[O] = y; x[M] = h; x = np.concatenate([yr[:FIRST], x * s + c]); r[arm] = filtfilt(*lp, x, axis=0)[FIRST:][M] * unit[:, 0] + unit[:, 1]
                    return r
                base = ["full"] + (["popn", "plain", "sham", "line"] if iv == 0 else []); tg = lambda arm: tag if arm in ("full", "cover", "other") else "-"
                for t, sizes in (("gap", GAPS), ("sparse", SPARSE)):
                    for q in sizes:
                        if t == "gap" and q * 3 > N: continue
                        masks = [al[(al // q) % 2 == b] for b in (0, 1)] if t == "gap" else [al[al % q != 0]]; arms = (base if t in TASKS else []) + (["other"] if t == "gap" and "gapother" in TASKS and mine else [])
                        for M in masks:
                            for arm, v in rebuild(np.setdiff1d(al, M), M, arms).items() if arms else ():
                                k = f"{t}{'other' if arm == 'other' else ''}|{q}|{'full' if arm == 'other' else arm}|{tg(arm)}|{nm}"
                                if arm == "cover": P[k] = P.get(k, 0) + v / len(masks)
                                else: P.setdefault(k, np.full((N, nf), np.nan))[M] = v
        p = Path(out) / "parts" / f"{sp}__{m}.npz"; p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, **{k: np.asarray(v, np.float32) for k, v in P.items()}); os.replace(tmp, p)
    return m, round(time.time() - t0)

if __name__ == "__main__":
    import multiprocessing as mp
    set_, pop, out, procs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); only = None if len(sys.argv) < 6 or sys.argv[5] == "all" else sys.argv[5].split(","); ms = ALL if len(sys.argv) < 7 or sys.argv[6] == "all" else sys.argv[6].split(","); val = sys.argv[7] if len(sys.argv) > 7 else "tv"
    runs = runs_of(set_, ["cf2"]); sps = [s for s in splits_of(set_, runs, val) if not only or s in only]; c = max(1, procs // len(ms)); print(set_, len(sps), "splits", "offline" if OFFLINE else "past EEG only", "lags from", 1 - CFG["A"], VAR, TASKS, "unfiltered fMRI" if all(r.get("Yraw") is not None for r in runs) else "NO unfiltered fMRI: no gap tasks", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(set_, val, m, q, pop, out) for q in [sps[i::c] for i in range(c)] if q for m in ms]): print(x, flush=True)
    for s in sps: Z = [np.load(Path(out) / "parts" / f"{s}__{m}.npz") for m in ms]; np.savez(Path(out) / f"{s}.npz", **{k: np.mean([z[k] for z in Z], 0) for k in Z[0].files})
    print("DONE", set_, len(sps), "splits")
