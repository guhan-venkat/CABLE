"""Alertness-aware CABLE: train on some people, predict others. One script for every dataset and split.

    python cablea.py SET OUTDIR PROCS [splits: all or a,b,c] [members: all or m01,...] [val: tv|to]

SET: nb_dev17 (17 development people, one left out in turn)  dgdev (ds006040, 28 people, 7 folds, development)  nb_held (train 17, test the 5 untouched)  C1a  C1b  C3  C4  C3sleep (train on rest runs, test the held-out people's sleep runs)  C3all (train on rest and sleep runs, test the held-out people's rest and sleep runs)
Several data sets at once: "ZS:nb+rest>ucl" (train on the first ones, test on the last), "LODO:nb+rest+odd+dg+ucl+nat" (each data set left out in turn), "CV8:nb+rest+..." (8 folds of people, every data set in every fold).
For every split and member: PCA on training people, running scores with a population prior on their variance, smooth lags 0.8-24 s,
features times [1, sqrt(g) x alertness], ridge with an own deviation for every training person. Alertness = posterior alpha minus theta
log power, 5 s causal average, scaled on training people. Penalty and g are picked inside the training people (leave one out), once for
the whole 12-member average. Members are averaged as they come out, in target units. Nothing done to a test person's EEG uses later EEG (AHEAD=n in the environment lets the output wait for n x 0.8 s of EEG after the volume; 0 everywhere unless said).
Writes OUTDIR/{split}.npz with test predictions of the average and of every member. Prints no score."""
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("EVIDENCE", "/data/evidence")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
sys.path[:0] = ["/data/code/cable2", "/data/code/bridge009"]
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.signal import lfilter
from scipy.sparse.linalg import eigsh
import b9lib, b9rev2
MEM = b9rev2.FROZEN; ALL = list(MEM); EV = Path(os.environ["EVIDENCE"]) / "bridge009"; FOLDS = Path(os.environ.get("FOLDS", "/data/code/bridge009/results")); FIRST = 12
CFG = dict(K=40, L=30, A=int(os.environ.get("AHEAD", "0")), lagsd=1.5, n0=1000., rho=.3, stau=5.); GRID = [dict(g=g, lam=l) for g in (0., .15, .3, .6) for l in (1e3, 3e3, 1e4, 3e4)]
START = [float(x) for x in os.environ["START"].split(",")] if os.environ.get("START") else None      # a,b: the running scaling starts from the training people's averages (start.py)
INTER = bool(os.environ.get("INTER"))                                         # with START: the alertness term gets component scores centred on the recording's own past; a constant offset of a person would otherwise be multiplied by the alertness course
if os.environ.get("G0"): GRID = GRID[:4]                                       # development only: weights that do not change with alertness
if os.environ.get("GRIDSET"): GRID = [dict(g=float(x.split(":")[0]), lam=float(x.split(":")[1])) for x in os.environ["GRIDSET"].split(",")]      # development only: g:lam,g:lam
HEART = os.environ.get("HEART")                                               # folder of the same run without the heart: heart rate and its spread become a second input (heart.py) with a prior strength h of their own; without it nothing below changes
NOEEG = bool(os.environ.get("NOEEG"))                                         # control: the EEG columns are set to zero, heart rate is the only input (with HEART; the strength h is picked again)
def grid(sp):
    """the settings tried in one split; with the heart: the pair (g, lam) picked without it and the best pair with g = 0, each with the four values of h"""
    if not HEART: return GRID
    z = np.load(Path(HEART) / f"{sp}.npz"); a, b = [json.loads(str(z[k])) for k in ("picked", "picked_nostate")]; return [dict(s, h=h) for s in ([a] if a == b else [a, b]) for h in (3., 10., 30., 100.)]
POST = [6, 7, 8, 9, 14, 15, 19, 20, 21]; HELD = {"sub07", "sub11", "sub16", "sub18", "sub21"}

def zs(x): return (x - x.mean(0)) / (x.std(0) + 1e-9)
def corr(a, b): return (zs(a) * zs(b)).mean(0)

# ---------------------------------------------------------------- data: list of runs with features, targets, TR, absolute spectrum
def ext(root, fams, prefix="v26_", names=None, tag=""):
    out = []
    for f in sorted(Path(root).glob("*.npz")):
        n = f.stem
        if "-run" in n: s, r = n.split("-run"); n = f"sub{int(s.split('-')[1]):02d}-scan{int(r):02d}"
        if names is not None and n not in names: continue
        z = np.load(f); out.append({"run": tag + n, "sub": n.split("-scan")[0], "valid": np.isfinite(z[prefix + "cf2"]).all(1), "Ynb": z["Ynb"], "Yraw": z["Yraw"] if "Yraw" in z.files else np.load(q) if (q := Path(root).parent / f"raw7/{f.stem}.npy").exists() else None, **{k: z[prefix + k] for k in fams}, "abs": z["v26_cf2"]})
    lost = sorted(set(names or []) - {r["run"][len(tag):] for r in out}); assert not lost, f"{root}: no file for {lost}"; return out
def names_of(f): return set(json.loads((FOLDS / f).read_text())["runs"])
def source(d, fams):
    """all runs of one data set; run and person carry the data set's name in front when several are mixed"""
    if d == "dg":                                                            # ds006040: eyes closed, eyes open, checkerboard, tasks
        out = []
        for f in sorted((EV / "dg").glob("*.npz")):
            z = np.load(f); s, t, r = f.stem.split("_"); Y = z["Y7"]; k = np.arange(int(len(Y) * .8 / 2.0)); row = np.clip(np.round(k * 2.0 / .8 - .5).astype(int), 0, len(Y) - 1); n = f"dg{int(s.split('-')[1]):03d}-scan{t.split('-')[1]}{r.split('-')[1]}"
            if np.isfinite(Y[row]).all() and Y[row].std(0).min() > 0 and z["valid"].mean() >= .5: out.append({"run": n, "sub": n.split("-scan")[0], "valid": z["valid"] & np.isfinite(z["cf2"]).all(1), "Ynb": Y[row], **{q: z[q] for q in fams}, "abs": z["cf2"]})
    elif d == "nb":
        out = b9rev2.nb_runs(fams)
        for r in out: r["abs"] = np.load(EV / f"feat2/{r['run']}.npz")["cf2"][:len(r["valid"])]; q = EV / f"raw7/{r['run']}.npy"; r["Yraw"] = np.load(q) if q.exists() else None      # Yraw: the seven signals before the 0.15 Hz filter
        if os.environ.get("TARGETS") == "65":
            for r in out: r["Ynb"] = np.load(EV / f"y65/{r['run']}.npy"); q = EV / f"raw65/{r['run']}.npy"; r["Yraw"] = np.load(q) if q.exists() else None      # all 64 regions and the global signal
    elif d == "rest":
        out = ext(EV / "ds003768/cache3", fams, names=names_of("c3_folds.json"))
        if os.environ.get("TARGETS") == "65":
            for r in out: r["Ynb"], r["Yraw"] = np.load(EV / f"ds003768/y65/{r['run']}.npy"), None      # regions64.py targets
    elif d == "sleep": out = ext(EV / "sleep/cache3", fams, names=set(json.loads((FOLDS / "sleep_runs.json").read_text())), tag="sleep_")
    elif d == "odd":
        out = ext(EV / "ds000116/cache3", fams, names=names_of("c4_folds.json"))
        if os.environ.get("TARGETS") == "65":
            for r in out: r["Ynb"], r["Yraw"] = np.load(EV / f"ds000116/y65/{r['run']}.npy"), None      # regions64.py targets C4
    else: out = ext(EV / f"{d}/cache3", fams)                                # ucl, nat
    assert out, f"no runs found for {d}"
    for r in out:
        r["tr"], r["set"] = TRS[d], d
        if os.environ.get("GSR"):                                            # check: the regions without the global signal (last column), which is taken out by regression within the scan; it stays in as the last target
            for k in ("Ynb", "Yraw"):
                if r.get(k) is not None: y = np.asarray(r[k], np.float64); g = np.c_[np.ones(len(y) - FIRST), y[FIRST:, -1]]; b = np.linalg.lstsq(g, y[FIRST:, :-1], rcond=None)[0]; r[k] = np.c_[y[:, :-1] - np.c_[np.ones(len(y)), y[:, -1]] @ b, y[:, -1]]
    return out
TRS = dict(nb=2.1, rest=2.1, sleep=2.1, odd=2.0, dg=2.0, ucl=2.16, nat=2.1); PLAIN = dict(nb_dev17="nb", nb_held="nb", C1a="nb", C1b="nb", C3="rest", C4="odd", dgdev="dg")
def mixed(set_): kind, x = set_.split(":"); return kind, [q.split("+") for q in x.split(">")]
def runs_of(set_, fams):
    if ":" in set_:
        out = []
        for d in dict.fromkeys(q for p in mixed(set_)[1] for q in p):
            for r in source(d, fams): out.append(dict(r, run=f"{'rest' if d == 'sleep' else d}:{r['run']}", sub=f"{'rest' if d == 'sleep' else d}:{r['sub']}"))
        return out
    if set_ in ("C3sleep", "C3all"): return source("rest", fams) + source("sleep", fams)
    return [r for r in source(PLAIN[set_], fams) if set_ != "nb_dev17" or r["sub"] not in HELD]
def splits_of(set_, runs, val):
    subs = [r["sub"] for r in runs]; nm = [r["run"] for r in runs]; R = FOLDS
    if ":" in set_:
        kind, parts = mixed(set_); of = [r["set"] for r in runs]; al = range(len(runs))
        if kind == "ZS":
            stop = {u for d in parts[0] for j, u in enumerate(sorted({x for x in subs if x.startswith(d + ":")})) if j % 6 == 2} if val == "to" else set()
            out = {"_".join(parts[1]): ([i for i in al if of[i] in parts[0] and subs[i] not in stop], [i for i in al if of[i] in parts[1]])}
        elif kind == "LODO": out = {d: ([i for i in al if of[i] != d and not (d == "rest" and of[i] == "sleep")], [i for i in al if of[i] == d]) for d in parts[0] if d != "sleep"}
        else: K = int(kind[2:]); fold = {u: k % K for d in dict.fromkeys(u.split(":")[0] for u in subs) for k, u in enumerate(sorted({x for x in subs if x.startswith(d + ":")}))}; out = {f"cv{k}": ([i for i in al if fold[subs[i]] != k], [i for i in al if fold[subs[i]] == k]) for k in range(K)}
        assert val == "tv" or kind == "ZS", "`to` is only defined for ZS here"
        for k, (tr, te) in out.items(): assert not {subs[i] for i in tr} & {subs[i] for i in te} and tr and te, k
        return out
    if set_ == "nb_dev17": return {s: ([i for i, x in enumerate(subs) if x != s], [i for i, x in enumerate(subs) if x == s]) for s in sorted(set(subs))}
    if set_ == "dgdev": U = sorted(set(subs)); return {f"dg{k}": ([i for i, x in enumerate(subs) if U.index(x) % 7 != k], [i for i, x in enumerate(subs) if U.index(x) % 7 == k]) for k in range(7)}
    if set_ == "nb_held": VAL = {"sub06", "sub13", "sub15", "sub22"}; return {"held5": ([i for i, x in enumerate(subs) if x not in HELD and not (val == "to" and x in VAL)], [i for i, x in enumerate(subs) if x in HELD])}      # the split released with UnEBOLT: 18 training scans, 5 validation scans, 6 test scans
    sp = json.loads((R / "confirm_splits.json").read_text())[set_] if set_ in ("C1a", "C1b") else json.loads((R / ("c4_folds.json" if set_ == "C4" else "c3_folds.json")).read_text())["folds"]; out = {}
    for s in sp:
        te, va = set(s["test"]), set(s["val"]); tp = set(s.get("test_people") or {n.split("-scan")[0] for n in te})
        if set_ == "C3sleep": out[s["name"]] = ([i for i, n in enumerate(nm) if not n.startswith("sleep_") and subs[i] not in tp and not (val == "to" and n in va)], [i for i, n in enumerate(nm) if n.startswith("sleep_") and subs[i] in tp])
        elif set_ == "C3all": vp = set(s.get("val_people") or {n.split("-scan")[0] for n in va}); out[s["name"]] = ([i for i, x in enumerate(subs) if x not in tp and not (val == "to" and x in vp)], [i for i, x in enumerate(subs) if x in tp])
        else: out[s["name"]] = ([i for i, n in enumerate(nm) if n not in te and not (val == "to" and n in va)], [i for i, n in enumerate(nm) if n in te])
    for k, (tr, te) in out.items(): assert not {subs[i] for i in tr} & {subs[i] for i in te}, k
    if set_ != "C1b": n = np.bincount([i for _, te in out.values() for i in te], minlength=len(nm)); lost = [x for i, x in enumerate(nm) if n[i] != 1 and not (set_ == "C3sleep" and not x.startswith("sleep_"))]; assert not lost, f"tested never or twice: {lost}"
    return out

# ---------------------------------------------------------------- model pieces
def vols(r, tr=None): tr = r["tr"]; v = np.arange(FIRST, len(r["Ynb"])); return v, np.clip(np.round(v * tr / .8 - .5).astype(int), 0, len(r["valid"]) - 1)
def alertness(r):
    x = r["abs"].astype(np.float64); ok = np.isfinite(x).all(1); i = np.maximum.accumulate(np.where(ok, np.arange(len(x)), 0)); x = x[i]; x[:np.argmax(ok)] = x[np.argmax(ok)]; P = x.reshape(len(x), 26, 22)
    d = P[:, POST, 4:6].mean((1, 2)) - P[:, POST, 1:3].mean((1, 2)); a = np.exp(-.8 / CFG["stau"]); return lfilter([1 - a], [1, -a], d) / lfilter([1 - a], [1, -a], np.ones(len(d)))
def prior_z(R, lam, own=False):
    n = np.arange(1, len(R) + 1)[:, None]; m = np.cumsum(R, 0) / n; v = np.cumsum(R ** 2, 0) / n - m ** 2; s = np.sqrt((CFG["n0"] * lam + n * np.maximum(v, 0)) / (CFG["n0"] + n))
    if START and not own: return (R - m * n / (START[0] + n)) / (s + 1e-9)
    o = (R - m) / (s + 1e-9); o[:2] = 0; return o
def lag_basis():
    l = np.arange(1 - CFG["A"], CFG["L"] + 1) * .8; w, V = np.linalg.eigh(np.exp(-.5 * ((l[:, None] - l[None]) / CFG["lagsd"]) ** 2)); k = w > w.max() * 1e-3; return V[:, k] * np.sqrt(w[k])
def lagged(Z, lam, row, Bl):
    X = np.clip(Z, -3, 3) * np.sqrt(lam / lam[0]); F = np.stack([np.where(((row - l >= 0) & (row - l < len(X)))[:, None], X[np.clip(row - l, 0, len(X) - 1)], 0) for l in range(1 - CFG["A"], CFG["L"] + 1)], 1); return np.einsum("nlk,lb->nbk", F, Bl).reshape(len(row), -1)      # never centred here: that would use later EEG
def design(F, runs, n, mm, A, VR, tr, te, Bl, inter=False):
    """components, their scale and the alertness scale come from the training scans; returns lagged component scores and standardised alertness of every scan"""
    N = sum(n[i] for i in tr); mu = sum(mm[i] for i in tr) / N; D0 = len(mu); C = np.zeros((D0, D0))
    for i in tr: x = F[i][runs[i]["valid"]]; C += x.T @ x
    C -= N * np.outer(mu, mu); lam_, V = eigsh(C, k=CFG["K"], which="LA", v0=np.ones(D0), tol=1e-7); o = np.argsort(-lam_); lam_, V = lam_[o] / N, V[:, o]; use = tr + te
    G = {i: lagged(prior_z((F[i] - mu) @ V, lam_), lam_, VR[i][1], Bl) for i in use}; new = lambda i: np.clip(VR[i][1] + CFG["A"] - 1, 0, len(A[i]) - 1); aa = np.concatenate([A[i][new(i)] for i in tr])      # like lag 1: the newest bin that ends before the volume starts
    st = {i: np.clip((A[i][new(i)] - aa.mean()) / aa.std(), -3, 3)[:, None] for i in use}                         # clipped like the features, for states deeper than any in training
    return (G, st, {i: lagged(prior_z((F[i] - mu) @ V, lam_, own=True), lam_, VR[i][1], Bl) for i in use}) if inter else (G, st)
def inputs(G, a, g, H=None, h=0., Ga=None): return np.c_[tuple([G] + ([np.sqrt(g) * a * (G if Ga is None else Ga)] if g else []) + ([np.sqrt(h) * H] if h else []))] if g or h else G
def controls(st, tr, i, k=10):
    """alertness courses that should not work as well as the scan's own: sham (k training scans, evenly spaced from the least to the most alert), swap (own average, their changes over time), level (running average of the own past)"""
    o = sorted(tr, key=lambda j: st[j].mean()); d = [o[int((q + .5) * len(o) / k)] for q in range(k)]; n = len(st[i]); z = [np.resize(st[j][:, 0], n)[:, None] for j in d]
    return dict(sham=z, swap=[st[i].mean() + v - v.mean() for v in z], level=[(np.cumsum(st[i][:, 0]) / np.arange(1, n + 1))[:, None]])
def member_job(a):
    set_, val, m, only, out = a; cfg = MEM[m]; runs = runs_of(set_, cfg["fams"]); Bl = lag_basis(); t0 = time.time()
    if START:
        import start; RAW, sizes = zip(*[start.raw(r, cfg) for r in runs]); sizes = sizes[0]
        for r in runs: [r.pop(f) for f in cfg["fams"] if f != "abs"]
    else: F = [b9lib.featurize(r, cfg) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]
    n = [int(r["valid"].sum()) for r in runs]; subs = [r["sub"] for r in runs]; names = [r["run"] for r in runs]
    A = [alertness(r) for r in runs]; VR = [vols(r) for r in runs]; Y = [zs(r["Ynb"][v].astype(np.float64)) for r, (v, _) in zip(runs, VR)]
    if HEART: import heart; HR = [heart.rows(r) for r in runs]
    for sp, (tr, te) in splits_of(set_, runs, val).items():
        p = Path(out) / "parts" / f"{sp}__{m}.npz"
        if (only and sp not in only) or p.exists(): continue
        gs = grid(sp)
        if START: F = start.scale(RAW, sizes, [r["valid"] for r in runs], tr, tr + te, *START); mm = {i: F[i][runs[i]["valid"]].sum(0, dtype=np.float64) for i in tr}
        use = tr + te; G, st, *q = design(F, runs, n, mm, A, VR, tr, te, Bl, INTER); GA = q[0] if q else G
        if NOEEG: G = GA = {i: np.zeros_like(x) for i, x in G.items()}
        ctl = {i: controls(st, tr, i) if Y[i].shape[1] <= 7 else {} for i in te}                     # no controls for the 65-signal version, to save disk
        pers = sorted({subs[i] for i in tr}); P, PI, PS = {}, {}, {}; HM = heart.maps(HR, use, tr, VR) if HEART else dict.fromkeys(use)
        if HEART:                                                            # control: every test scan with the heart of the next scan that belongs to another person, same weights
            far = {i: next(k for k in use[use.index(i) + 1:] + use if subs[k] != subs[i]) for i in te}; HO = heart.maps({**dict(enumerate(HR)), **{i: np.resize(HR[far[i]], (len(HR[i]), HR[i].shape[1])) for i in te}}, use, tr, VR)
        for g, h in sorted({(s["g"], s.get("h", 0.)) for s in gs}):
            Xt = {i: inputs(G[i], st[i], g, HM[i], h, GA[i]) for i in use}; X = {i: Xt[i] - Xt[i].mean(0) for i in tr}; W = {}      # training scans are centred, test scans are not
            for q in pers:
                ii = [i for i in tr if subs[i] == q]; Xp = np.concatenate([X[i] for i in ii]); Yp = np.concatenate([Y[i] for i in ii])
                if len(Xp) <= Xp.shape[1]: e, U = eigh(Xp @ Xp.T, check_finite=False); e = np.maximum(e, 0); W[q] = (e, U.T @ Xp, U.T @ Yp)
                else: e, U = eigh(Xp.T @ Xp, check_finite=False); e = np.maximum(e, 1e-9); s = np.sqrt(e); W[q] = (e, s[:, None] * U.T, (U.T @ (Xp.T @ Yp)) / s[:, None])
            for j, s in enumerate(gs):
                if (s["g"], s.get("h", 0.)) != (g, h): continue
                Nq, b = {}, {}
                for q in pers: e, M, Uy = W[q]; d = 1 / (CFG["rho"] * e + s["lam"]); Nq[q] = M * np.sqrt(d)[:, None]; b[q] = M.T @ (d[:, None] * Uy)
                At = sum(x.T @ x for x in Nq.values()); bt = sum(b.values()); I = np.arange(len(At))
                def solve(S, v): S = S.copy(); S[I, I] += 1; return cho_solve(cho_factor(S, lower=True, overwrite_a=True, check_finite=False), v, check_finite=False)
                w = solve(At, bt)
                for i in te:
                    P[(j, i)] = (Xt[i] @ w).astype(np.float32)
                    if h: PS[("other", j, i)] = (inputs(G[i], st[i], g, HO[i], h, GA[i]) @ w).astype(np.float32)
                    if g: k = G[i].shape[1]; a, b_ = G[i] @ w[:k] + (np.sqrt(h) * HM[i] @ w[2 * k:] if h else 0), np.sqrt(g) * (GA[i] @ w[k:2 * k]); PS.update({(c, j, i): np.stack([a + v * b_ for v in z]).astype(np.float32) for c, z in ctl[i].items()})
                for q in pers:
                    w = solve(At - Nq[q].T @ Nq[q], bt - b[q])
                    for i in tr:
                        if subs[i] == q: PI[(j, i)] = (Xt[i] @ w).astype(np.float32)
        p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, **{f"te|{j}|{names[i]}": v for (j, i), v in P.items()}, **{f"in|{j}|{names[i]}": v for (j, i), v in PI.items()}, **{f"{c}|{j}|{names[i]}": v for (c, j, i), v in PS.items()}); os.replace(tmp, p)
    return m, round(time.time() - t0)
def combine(a):
    """pick one setting for the average of all members on the training people, then average the members' test predictions"""
    set_, val, sp, ms, out, Y = a; Z = {m: np.load(Path(out) / "parts" / f"{sp}__{m}.npz") for m in ms}; ks = Z[ms[0]].files; sc = []; GRID = grid(sp)
    for j in range(len(GRID)):
        d = {}
        for k in ks:
            if k.startswith(f"in|{j}|"): n = k.split("|")[2]; d.setdefault(n.replace("sleep_", "").split("-scan")[0], []).append(corr(np.mean([Z[m][k] for m in ms], 0), Y[n]).mean())
        sc.append(float(np.mean([np.mean(v) for v in d.values()])))
    g0 = [j for j, s in enumerate(GRID) if s["g"] == 0]; jb = int(np.argmax(sc)); j0 = g0[int(np.argmax([sc[j] for j in g0]))]; r = {}
    for k in ks:
        if k.startswith("te|0|"):
            n = k.split("|")[2]; r[f"ens|{n}"] = np.mean([Z[m][f"te|{jb}|{n}"] for m in ms], 0); r[f"nostate|{n}"] = np.mean([Z[m][f"te|{j0}|{n}"] for m in ms], 0); r.update({f"{m}|{n}": Z[m][f"te|{jb}|{n}"] for m in ms}); r.update({f"{c}|{n}": np.mean([Z[m][f"{c}|{jb}|{n}"] for m in ms], 0) if GRID[jb]["g"] else r[f"ens|{n}"][None] for c in ("sham", "swap", "level") if f"{c}|1|{n}" in ks or any(k.startswith(c + "|") for k in ks)})
    if HEART: r.update({f"{c}|{k.split('|')[2]}": np.mean([Z[m][f"other|{j}|{k.split('|')[2]}"] for m in ms], 0) for c, j in (("other", jb), ("other0", j0)) for k in ks if k.startswith("te|0|")})
    np.savez(Path(out) / f"{sp}.npz", **r, picked=json.dumps(GRID[jb]), picked_nostate=json.dumps(GRID[j0]), inner=np.array(sc)); return sp, GRID[jb], GRID[j0], round(sc[jb], 4), round(sc[j0], 4)
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); only = None if len(sys.argv) < 5 or sys.argv[4] == "all" else sys.argv[4].split(","); ms = ALL if len(sys.argv) < 6 or sys.argv[5] == "all" else sys.argv[5].split(","); val = sys.argv[6] if len(sys.argv) > 6 else "tv"
    t = time.time(); runs = runs_of(set_, ["cf2"]); sps = [s for s in splits_of(set_, runs, val) if not only or s in only]; Y = {r["run"]: zs(r["Ynb"][FIRST:].astype(np.float64)) for r in runs}; print(set_, val, len(runs), "runs", len({r["sub"] for r in runs}), "people", len(sps), "splits", flush=True)
    chunks = [sps[i::max(1, procs // len(ms))] for i in range(max(1, procs // len(ms)))]
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(member_job, [(set_, val, m, c, out) for c in chunks if c for m in ms]): print(x, flush=True)
        for x in pool.imap_unordered(combine, [(set_, val, s, ms, out, Y) for s in sps]): print("picked", *x, flush=True)
    print(f"DONE {set_} {time.time()-t:.0f}s")
