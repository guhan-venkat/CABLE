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
    motion|c     the volumes are hidden that a scan with much head movement would lose: movement patterns of other people (motion_masks.npz), c = 1, 2, 3: three draws
    motionx|c    the same volumes, and the EEG recorded during them is thrown away too, with every feature window that touches it (up to 4 s after); heartbeats are kept
pop, first, other, rest work on the low-pass filtered signals that are scored. gap, gapother, sparse, motion and motionx start from unfiltered volumes: the hidden ones are filled in,
then the completed scan is filtered, so nothing of a hidden volume can reach its neighbours through the filter.

Arms
    full   everything                         popn   population weights and noise model, no personal weights
    plain  no EEG (noise model only)          line   straight line between known volumes
    own    the person's fMRI and EEG without the training people (first, other, rest)
    sham   personal weights from another test person (first, other, rest); EEG of another scan (gap, sparse)
    cover  share of unknown volumes inside the 95% range the model gives, per signal
    fin    THE FINAL MODEL (with EVID set): how far the weights of the person may move from those of the population is learned from the person's known volumes, one signal at a time; the heart keeps the weights of the
           population. cover_fin, weights belong to it; finsham: another person's scans as the known ones (first, other, rest), the EEG of another scan (gap, motion)"""
import json, os, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent)]
from cablea import *
from scipy.signal import butter, filtfilt

MINUTES, KS, GAPS, SPARSE, MOTION = [json.loads(os.environ.get(k, v)) for k, v in (("MINUTES", "[1, 2, 3, 5, 8, 11]"), ("KS", "[1, 2, 3, 5]"), ("GAPS", "[2, 5, 10, 20, 40, 80]"), ("SPARSE", "[2, 5, 10, 20]"), ("MOTION", "[1, 2, 3]"))]
NL, FREE = 90, 100.                                                          # longest lag of the noise autocovariance (volumes); variance of a scan's unknown mean
VAR = json.loads(os.environ.get("VARIANTS", "[[0.3, 2e-3]]"))                # (rho, t2): chosen on the 17 development people; more than one pair only there
OWN = json.loads(os.environ.get("OWN", "[3e-3]"))                            # prior variance of the arm "own", chosen on the same people
OFFLINE = int(os.environ.get("OFFLINE", "0"))                                # 1: EEG from after the volume is used too
TASKS = os.environ.get("TASKS", "first,other,rest,gap,gapother,sparse,motion,motionx").split(",")
EVID = json.loads(os.environ.get("EVID", "null"))                            # THE PERSONAL STEP (arm fin): [personal variances of the EEG weights], and optionally [those of the heart weights, default 0 only]. How far the weights of a person may move is learned from the person's own known volumes (see weigh)
SHAMGAPS = json.loads(os.environ.get("SHAMGAPS", "null"))                    # gap lengths for which the arm finsham is computed (null: all, and the movement gaps)
SAVEGRID = bool(os.environ.get("SAVEGRID"))                                  # also keep the prediction of every single setting (development)
solve = np.linalg.solve

def moved(name, N, draw):
    """hidden volumes of a scan of N volumes: movement patterns of other people, one after another until the scan is full. Which ones depends only on the name of the scan and the draw"""
    z = np.load(Path(__file__).resolve().parent / "motion_masks.npz"); me = f"-{name.replace('sleep_', '').split('-scan')[0][-2:]}-"; ks = [k for k in z.files if me not in k or "sub" not in name]; r = np.random.default_rng([draw, *name.encode()]); m = np.zeros(0, bool)
    for k in r.permutation(len(ks)):
        m = np.r_[m, z[ks[k]]]
        if len(m) >= N: break
    m = m[:N]; return np.where(m)[0]

def no_eeg(r, M, win=4.0):
    """the scan without the EEG of volumes M (counted from volume 12): every 0.8 s row whose feature window of up to 4 s touches one of them is marked as missing"""
    e = (np.arange(len(r["valid"])) + 1) * .8; bad = np.zeros(len(e), bool)
    for v in np.asarray(M) + FIRST: bad |= (e > v * r["tr"]) & (e - win < (v + 1) * r["tr"])
    return dict(r, valid=r["valid"] & ~bad, abs=np.where(bad[:, None], np.nan, r["abs"]))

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

BLOCKS = (20, 40) if SAVEGRID else (20,)                                     # volumes hidden at a time when the settings are compared on the known volumes themselves (40: development only)
def pieces(given, B):
    """the known volumes in stretches of at most B neighbours, as rows of the stacked data"""
    out, o = [], 0
    for g in given:
        v = np.asarray(g[1]); cut = np.r_[0, np.where(np.diff(v) != 1)[0] + 1, len(v)]
        for a, b in zip(cut[:-1], cut[1:]): m = max(1, int(round((b - a) / B))); out += [o + a + q for q in np.array_split(np.arange(b - a), m)]
        o += len(v)
    return out
def left_out(Ai, z, blocks):
    """every stretch of known volumes predicted from all others (closed form): sum of squared errors, log density"""
    sse = lpd = 0.
    for b in blocks: c = cho_factor(Ai[np.ix_(b, b)], lower=True, check_finite=False); e = cho_solve(c, z[b], check_finite=False); sse += e @ e; lpd += np.log(np.diag(c[0])).sum() - .5 * e @ z[b]
    return sse, lpd
def krige_ev(given, new, S, V, rho):
    """krige for every setting (a, b) in V: prior covariance of the weights around the population's = a (C + rho I) for the EEG columns + b rho I for the heart columns.
    given and new carry the three factors (X chol(C), X of the EEG, X of the heart) in place of U. Returns predictions and their SD (settings x volumes x signals) and the log evidence of the known volumes (settings x signals)"""
    G = [np.concatenate([g[3][c] for g in given]) for c in range(3)]; KK, KN, kd = [f @ f.T for f in G], [new[3][c] @ G[c].T for c in range(3)], [(new[3][c] ** 2).sum(1) for c in range(3)]
    o = np.cumsum([0] + [len(g[1]) for g in given]); r = np.concatenate([g[4] - g[2] for g in given]); nf = r.shape[1]; P, Sd, LL = np.zeros((len(V), len(new[1]), nf)), np.zeros((len(V), len(new[1]), nf)), np.zeros((len(V), nf, 1 + 2 * len(BLOCKS))); bl = [pieces(given, B) for B in BLOCKS]
    for s in range(nf):
        T0, B0 = np.zeros((o[-1], o[-1])), np.zeros((len(new[1]), o[-1]))
        for k, g in enumerate(given):
            q = slice(o[k], o[k + 1]); T0[q, q] = toep(S[s], g[1], g[1]) + FREE
            if g[0] == new[0]: B0[:, q] = toep(S[s], new[1], g[1]) + FREE
        for v, (a, b) in enumerate(V):
            A, B = T0 + a * (KK[0] + rho * KK[1]) + b * rho * KK[2], B0 + a * (KN[0] + rho * KN[1]) + b * rho * KN[2]
            f = cho_factor(A, lower=True, overwrite_a=True, check_finite=False); z = cho_solve(f, r[:, s], check_finite=False); P[v, :, s] = new[2][:, s] + B @ z; Ai = cho_solve(f, np.eye(len(A)), check_finite=False); LL[v, s] = np.r_[-.5 * r[:, s] @ z - np.log(np.diag(f[0])).sum(), np.concatenate([left_out(Ai, z, q) for q in bl])]
            Sd[v, :, s] = np.sqrt(np.maximum(a * (kd[0] + rho * kd[1]) + b * rho * kd[2] + S[s][0] + FREE - ((B @ Ai) * B).sum(1), 1e-9))
    return P, Sd, LL
def weigh(P, Sd, LL, V, how="fin"):
    """average over the settings V. fin, the final rule, one signal at a time: weight = exp(-half the sum of squared errors with which a setting predicts every stretch of 20 known volumes from the other known volumes)
    / max(variance / 1e-4, 1)^2. Development only: ev7, ev1 (evidence, signals together or one by one)"""
    L = -.5 * LL[:, :, 1] - 2 * np.log(np.maximum(np.array([a for a, _ in V]) / 1e-4, 1))[:, None] if how == "fin" else LL[:, :, 0]; L = L.sum(1, keepdims=True) if how == "ev7" else L
    W = np.exp(L - L.max(0)); W = (W / W.sum(0))[:, None]; p = (W * P).sum(0); return p, np.sqrt((W * (Sd ** 2 + (P - p) ** 2)).sum(0)), W[:, 0]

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
    tr_s = runs[next(iter(todo.values()))[1][0]]["tr"]; F = [b9lib.featurize(r, cfg) for r in runs]; Bl = lag_basis(); n = [int(r["valid"].sum()) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]
    subs, names, A, VR = [r["sub"] for r in runs], [r["run"] for r in runs], [alertness(r) for r in runs], [vols(r) for r in runs]; sleep = lambda i: "sleep_" in names[i]
    assert all(runs[i]["tr"] == tr_s for _, te in todo.values() for i in te), "one TR for all test scans"      # LODO over sets with different TR: one split per call
    Yf = [r["Ynb"][FIRST:].astype(np.float64) for r in runs]; Yr = [r["Yraw"].astype(np.float64) if r.get("Yraw") is not None else None for r in runs]; raw = all(y is not None for y in Yr); nf = Yf[0].shape[1]
    Y = [np.c_[zs(f), zs(y[FIRST:])] if raw else zs(f) for f, y in zip(Yf, Yr)]; HR = None; lp = butter(5, .15 / (.5 / tr_s), "low")          # columns: filtered signals, then unfiltered ones
    for sp, (tr, te) in todo.items():
        pk = json.loads(str(np.load(Path(pop) / f"{sp}.npz")["picked"])); g, lam, h = pk["g"], pk["lam"], pk.get("h", 0.); n0, ext = len(runs), {}
        if raw and "motionx" in TASKS:                                       # copies of the test scans without the EEG of the hidden volumes
            for i in te:
                for c in MOTION: r2 = no_eeg(runs[i], moved(names[i], len(Yf[i]), c)); ext[i, c] = len(runs); runs.append(r2); F.append(b9lib.featurize(r2, cfg)); A.append(alertness(r2)); VR.append(VR[i])
        use = tr + te + list(ext.values()); G, st = (design_offline if OFFLINE else design)(F, runs, n, mm, A, VR, tr, te + list(ext.values()), Bl); HM = dict.fromkeys(use)
        if NOEEG: G = {i: np.zeros_like(x) for i, x in G.items()}
        if h: import heart; HR = HR or [heart.rows(r) for r in runs[:n0]]; HM = heart.maps(HR + [HR[i] for i, _ in ext], use, tr, VR, offline=OFFLINE)      # populations fitted with HEART=1 carry h in their picks
        X = {i: inputs(G[i], st[i], g, HM[i], h) for i in use}
        w, C, res = population(X, Y, subs, tr, lam); mu = {i: X[i] @ w[:, :nf] for i in te}; Se = acov([res[i][:, :nf] for i in tr]); people = sorted({subs[i] for i in te}); P = {}
        if raw: mr = {i: X[i] @ w[:, nf:] for i in te}; Sr = acov([res[i][:, nf:] for i in tr]); S0 = acov([Y[i][:, nf:] for i in tr])
        if EVID:
            nh = HM[te[0]].shape[1] if h else 0; Lc = np.linalg.cholesky(C); de = len(C) - nh; fac = lambda x: (x @ Lc, x[:, :de], x[:, de:]); FF = {i: fac(X[i]) for i in te}; EV_ = [(a, b) for a in EVID[0] for b in ((EVID + [[0]])[1] if h else [0])]
            def ev_arms(given, new, S_, put_, name="fin", FF=FF):
                """given: (scan, volumes, mean, values)"""
                p, sd, L = krige_ev([(j, v, mean, tuple(f[v] for f in FF[j]), y) for j, v, mean, y in given], (new[0], new[1], new[2], tuple(f[new[1]] for f in FF[new[0]])), S_, EV_, CFG["rho"]); out_ = {}
                for nm_ in (name,) + (("ev7", "ev1") if SAVEGRID and name == "fin" else ()): q_, s_, W_ = weigh(p, sd, L, EV_, nm_ if nm_ in ("ev7", "ev1") else "fin"); put_(nm_, q_, s_); out_[nm_] = W_
                if SAVEGRID and name == "fin": [put_(f"g{a:g}_{b:g}", p[k], None) for k, (a, b) in enumerate(EV_)]
                return dict(out_, LL=L - L.max(0))
        for iv, (rho, t2, *dh) in enumerate(VAR):                             # third number: how far the heart's weights may move from person to person, as a share of what its strength h would allow (1 = the same prior as for the EEG)
            Dp = np.ones(len(C)); Dp[len(C) - (HM[te[0]].shape[1] if h else 0):] = dh[0] if dh else 1.; Rk = np.linalg.cholesky(t2 * (C + rho * np.diag(Dp))); U = {i: X[i] @ Rk for i in te}; tag = f"{rho:g},{t2:g}" + (f",{dh[0]:g}" if dh else "")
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
                if EVID and iv == 0:
                    for mi in MINUTES if "first" in TASKS else ():
                        k = int(round(mi * 60 / tr_s)); new = al[k:]
                        if N < k + 60: continue
                        kn = known(i, al[:k]); oth = [j for j in te if subs[j] == q2 and sleep(j) == sleep(i) and len(Yf[j]) >= k] if q2 != subs[i] else []
                        if oth: ev_arms([(oth[0], al[:k], mu[oth[0]][:k], known(oth[0], al[:k])[4])], (i, new, mu[i][new]), Se, lambda arm, v, e: put("first", mi, arm, "-", v, new), "finsham")
                        wt = ev_arms([(i, al[:k], kn[2], kn[4])], (i, new, mu[i][new]), Se, lambda arm, v, e: put("first", mi, arm, "-", v, new)); P[f"first|{mi}|weights|-|{nm}"] = wt["fin"]; P.update({f"first|{mi}|evidence|-|{nm}": wt["LL"][None]} if SAVEGRID else {})
                    for t, k, mine_, theirs in sc:
                        if q2 != subs[i] and len(theirs) >= max(1, k) and mine_ and not (t == "other" and len(mine_) < k): ev_arms([(j, np.arange(len(Yf[j])), mu[j], known(j)[4]) for j in theirs], (i, al, mu[i]), Se, lambda arm, v, e: put(t, k, arm, "-", v, al), "finsham")
                        if mine_ and not (t == "other" and len(mine_) < k): wt = ev_arms([(j, np.arange(len(Yf[j])), mu[j], known(j)[4]) for j in mine_], (i, al, mu[i]), Se, lambda arm, v, e: put(t, k, arm, "-", v, al)); P[f"{t}|{k}|weights|-|{nm}"] = wt["fin"]; P.update({f"{t}|{k}|evidence|-|{nm}": wt["LL"][None]} if SAVEGRID else {})
                if not raw or not {"gap", "gapother", "sparse", "motion", "motionx"} & set(TASKS): continue
                yr = Yr[i]; b0 = filtfilt(*lp, yr, axis=0)[FIRST:]; unit = np.array([np.polyfit(b0[:, s], Yf[i][:, s], 1) for s in range(nf)])      # only to give predictions in the units of the target; r does not depend on it
                j2 = tr[(5 * ii + 2) % len(tr)]; Xs = np.resize(X[j2], X[i].shape); shams = (Xs @ w[:, nf:], Xs @ Rk); Z = np.zeros((N, 1)); mine = [(j, np.arange(len(Yf[j])), mr[j], U[j], zs(Yr[j][FIRST:])) for j in later(subs[i], i)[:3]]
                def rebuild(O, M, arms, x_=None):
                    """unfiltered volumes O known, M hidden: fill M, filter the completed scan, return M. x_: design of the scan without the EEG of M"""
                    mr_, U_ = (mr[i], U[i]) if x_ is None else (x_ @ w[:, nf:], x_ @ Rk)
                    y = yr[FIRST:][O]; c, s = y.mean(0), y.std(0) + 1e-9; y = (y - c) / s; r = {}
                    for arm in arms:
                        e = np.zeros((len(M), nf)) if arm == "full" else None
                        if arm in ("full", "other"): h = krige([(i, O, mr_[O], U_[O], y)] + (mine if arm == "other" else []), (i, M, mr_[M], U_[M]), Sr, e)
                        elif arm == "popn": h = krige([(i, O, mr_[O], Z[O], y)], (i, M, mr_[M], Z[M]), Sr)
                        elif arm == "plain": h = krige([(i, O, 0 * mr[i][O], Z[O], y)], (i, M, 0 * mr[i][M], Z[M]), S0)
                        elif arm == "sham": h = krige([(i, O, shams[0][O], shams[1][O], y)], (i, M, shams[0][M], shams[1][M]), Sr)
                        elif arm == "line": h = np.stack([np.interp(M, O, y[:, q]) for q in range(nf)], 1)
                        if arm == "full": r["cover"] = (np.abs((yr[FIRST:][M] - c) / s - h) < 1.96 * e).mean(0)
                        x = np.zeros((N, nf)); x[O] = y; x[M] = h; x = np.concatenate([yr[:FIRST], x * s + c]); r[arm] = filtfilt(*lp, x, axis=0)[FIRST:][M] * unit[:, 0] + unit[:, 1]
                    return r
                if EVID and iv == 0:
                    for t, sizes in (("gap", GAPS), ("gapother", GAPS), ("sparse", SPARSE), ("motion", MOTION), ("motionx", MOTION)):
                        for q in sizes if t in TASKS and (t != "gapother" or mine) else ():
                            if t in ("gap", "gapother") and q * 3 > N: continue
                            masks = [al[(al // q) % 2 == b] for b in (0, 1)] if t in ("gap", "gapother") else [moved(nm, N, q)] if t.startswith("motion") else [al[al % q != 0]]; Xq = X[ext[i, q]] if t == "motionx" else X[i]; mq, Fq = (Xq @ w[:, nf:], {i: fac(Xq)}) if t == "motionx" else (mr[i], FF)      # motionx: the scan without the EEG around its hidden volumes; the heartbeats stay
                            for M in masks:
                                O = np.setdiff1d(al, M); y = yr[FIRST:][O]; c, sd0 = y.mean(0), y.std(0) + 1e-9
                                def keep(arm, v, e):
                                    x = np.zeros((N, nf)); x[O] = (y - c) / sd0; x[M] = v; x = np.concatenate([yr[:FIRST], x * sd0 + c]); P.setdefault(f"{t}|{q}|{arm}|-|{nm}", np.full((N, nf), np.nan))[M] = filtfilt(*lp, x, axis=0)[FIRST:][M] * unit[:, 0] + unit[:, 1]
                                    if e is not None: k_ = f"{t}|{q}|cover_{arm}|-|{nm}"; P[k_] = P.get(k_, 0) + (np.abs((yr[FIRST:][M] - c) / sd0 - v) < 1.96 * e).mean(0) / len(masks)
                                wt = ev_arms([(i, O, mq[O], (y - c) / sd0)] + ([(j, v, m_, y_) for j, v, m_, _, y_ in mine] if t == "gapother" else []), (i, M, mq[M]), Sr, keep, "fin", Fq)
                                if t in ("gap", "motion") and (SHAMGAPS is None or (t == "gap" and q in SHAMGAPS)): ev_arms([(i, O, shams[0][O], (y - c) / sd0)], (i, M, shams[0][M]), Sr, keep, "finsham", {i: fac(Xs)})
                                k_ = f"{t}|{q}|weights|-|{nm}"; P[k_] = P.get(k_, 0) + wt["fin"] / len(masks)
                                if SAVEGRID: k_ = f"{t}|{q}|evidence|-|{nm}"; P[k_] = np.stack([*P.get(k_, []), wt["LL"]])
                base = ["full"] + (["popn", "plain", "sham", "line"] if iv == 0 else []); tg = lambda arm: tag if arm in ("full", "cover", "other") else "-"
                for t, sizes in (("gap", GAPS), ("sparse", SPARSE), ("motion", MOTION), ("motionx", MOTION)):
                    for q in sizes:
                        if t == "gap" and q * 3 > N: continue
                        masks = [al[(al // q) % 2 == b] for b in (0, 1)] if t == "gap" else [moved(nm, N, q)] if t.startswith("motion") else [al[al % q != 0]]; arms = (base if t in TASKS else []) + (["other"] if t == "gap" and "gapother" in TASKS and mine else [])
                        for M in masks:
                            for arm, v in rebuild(np.setdiff1d(al, M), M, [a_ for a_ in arms if t != "motionx" or a_ in ("full", "popn")], X[ext[i, q]] if t == "motionx" and arms else None).items() if arms else ():
                                k = f"{t}{'other' if arm == 'other' else ''}|{q}|{'full' if arm == 'other' else arm}|{tg(arm)}|{nm}"
                                if arm == "cover": P[k] = P.get(k, 0) + v / len(masks)
                                else: P.setdefault(k, np.full((N, nf), np.nan))[M] = v
        del runs[n0:], F[n0:], A[n0:], VR[n0:]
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
