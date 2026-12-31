"""What is left of a prediction when everything recorded from the body, or the global signal, is regressed out of the measured and of the predicted signals, scan by scan (Part S: S5, S6, S7, S8).
    python takeout.py SET OUT.json NAME=KIND:PATH ...        kinds as in ../model/versus.py. First model = CABLE
Also swap:DIR (../swap/swap.py) and avg:x+y+z (average of models already named). Regressors, every one on a cubic B-spline basis of its delays, own response of every scan:
  heart   heart rate, from 8 s after the volume to 30 s before it            move    framewise displacement, 0 to 30 s (not NeuroBOLT)
  breath  size and rate of breathing, 0 to 40 s (NATVIEW)                     eye     pupil size and share of time without a pupil, 0 to 24 s (NATVIEW)
  emg     log power of EMG1-3 and EOG1-2 at 1-15 and 15-45 Hz, 0 to 24 s (NeuroBOLT)      loops   log power 1-45 Hz of the four wire loops (NeuroBOLT, 16 scans)
  body    all of these that the set has                                     g1      the global signal at the same volume      g7      the global signal at seven delays, three volumes before to three after
  body+g7 both.      Every set of regressors also from the next person (other|...): takes out as many numbers, but nothing of the person.
FINE=1 (Part V, V1; the set used in the paper): heart rate AND the spread of the beat intervals, both on splines with break points every 2 s where the response is fast (KNOTS), and the seven predictions of the trained
  model of the heart (the model called `heart` in the list). A model whose only input is the heart must then fall to zero: rows `heart, splines` show it before its own predictions are added. `all`, if it is in the list, is a model
  trained on every recorded body signal (bodymodels.py); its predictions are added to `body`. `curve` = the published response curve, made here. Further rows: `semi|body` (taken out of the prediction only), `smooth` (predictions through the
  0.15 Hz filter of the targets). MINVOL=n leaves out scans with fewer than n volumes after the first 12.
Also r inside three frequency bands (below .02, .02-.05, .05-.15 Hz). r per scan and signal; mean of seven signals (six without the global one for g1, g7, body+g7); scans inside a person, then people."""
import os, sys; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model30"), os.path.dirname(os.path.abspath(__file__))]
from versus import *
import heart
from heart_curves import rate, dt, CURVES
from scipy.interpolate import BSpline
import eegs
FINE = bool(os.environ.get("FINE")); MINVOL = int(os.environ.get("MINVOL", "0")); KNOTS = [-8, -4, *np.arange(-2, 14.01, float(os.environ.get("STEP", "2"))), 18, 24, 30]
FMRI = Path(os.environ.get("FMRI2", "/data/fmri2")); BODY = Path(os.environ.get("BODY", "/data/nat/body")); NAT = json.loads(Path(os.environ["NATNAMES"]).read_text()) if os.environ.get("NATNAMES") else None      # NATVIEW runs carry the names of its files here
def basis(lo, hi, n):
    k = np.r_[[lo] * 3, np.linspace(lo, hi, n - 2), [hi] * 3]; return [BSpline.basis_element(k[i:i + 5], extrapolate=False) for i in range(n)]
def spline(k): k = np.r_[[k[0]] * 3, k, [k[-1]] * 3].astype(float); return [BSpline.basis_element(k[i:i + 5], extrapolate=False) for i in range(len(k) - 4)]      # the same with break points of any distance
def course(t, v, at, lo, hi=None, n=None):
    """signal v at times t (s) -> one column per basis function of delay, at the times `at`; the first and last values are held outside the recording. lo, hi, n: n functions at equal distance; lo = list: its break points"""
    B = basis(lo, hi, n) if n else spline(lo); lo, hi = (lo, hi) if n else (lo[0], lo[-1])
    g = np.arange(at[0] - hi - 1, at[-1] - lo + 1, dt); x = np.interp(g, t, v - v.mean()); u = np.arange(lo, hi + dt / 2, dt); B = np.stack([np.nan_to_num(b(u)) for b in B]); j = np.round((at - g[0]) / dt).astype(int); L = np.round(u / dt).astype(int); return np.stack([(x[np.clip(j[:, None] - L[None], 0, len(x) - 1)] @ b) * dt for b in B], 1)
DELAYS = dict(move=(0, 30, 6), breath=(0, 40, 7), eye=(0, 24, 6), emg=(0, 24, 4), loops=(0, 24, 4)) | {k: (0, 24, int(os.environ[f"N_{k.upper()}"])) for k in ("emg", "loops", "eye") if os.environ.get(f"N_{k.upper()}")} | ({"breath": (0, 40, int(os.environ["N_BREATH"]))} if os.environ.get("N_BREATH") else {}) | ({"move": (0, 30, int(os.environ["N_MOVE"]))} if os.environ.get("N_MOVE") else {})
def signals(r):
    """{name: [(times in s after the first trigger, values), ...]}: everything recorded from the body in one run"""
    s, n = r["set"], r["run"].split(":")[-1]; N = len(r["Ynb"]); o = {}; g, h = rate(r); x = heart.rows(r)[:, 1]; s, n = ("nat", NAT[n]) if NAT else (s, n); o["heart"] = [(g, h), ((np.arange(len(x)) + 1) * .8, x)]
    if s == "nb":
        z = np.load(eegs.WORK / f"aux/{n}.npz"); t = (np.arange(len(z["mono"])) + 1) * .8 - 1.; p = np.exp(z["mono"].reshape(-1, 5, 22).astype(float)); hold = lambda x: x[np.maximum.accumulate(np.where(np.isfinite(x).all(1), np.arange(len(x)), np.argmax(np.isfinite(x).all(1))))]
        o["emg"] = [(t, q) for q in hold(np.log(np.c_[p[:, :, :7].sum(2), p[:, :, 7:].sum(2)])).T]
        if "loops" in z.files: o["loops"] = [(t, q) for q in hold(np.log(np.exp(z["loops"].reshape(-1, 4, 22).astype(float)).sum(2))).T]
    else:
        q = n.split("-scan"); f = Path(os.environ.get("UCLFMRI", "/data/evidence/ucl/fmri")) / f"sub-{q[0][3:]}_run-{int(q[1])}.npz" if s == "ucl" else FMRI / dict(rest="rest", odd="oddball", nat="fmri")[s] / (f"sub-{q[0][3:]}-run{int(q[1])}.npz" if s == "rest" else f"{q[0]}-scan{int(q[1]):02d}.npz" if s == "odd" else f"{n}.npz"); fd = np.load(f, allow_pickle=True)["fd"].astype(float); fd = np.r_[fd, np.repeat(fd[-1], max(0, N - len(fd)))]; o["move"] = [(np.arange(len(fd)) * r["tr"], np.log(fd + .02))]
    if s == "nat":
        z = np.load(BODY / f"{n}.npz", allow_pickle=True); use = lambda k: k in z.files and z[k].ndim == 2 and np.isfinite(z[k]).all() and z[k].std(0).max() > 0      # time zero is the first trigger; a value at the end of a bin uses the past only
        for k in ("breath", "eye"):
            if use(k): t = (np.arange(len(z[k])) + 1) * .8; o[k] = [(t, q) for q in z[k].T]
    return o
def regressors(r):
    """{name: volumes 12 to the end x columns} of one run"""
    at = np.arange(FIRST, len(r["Ynb"])) * r["tr"]; S = signals(r); o = {"heart": np.concatenate([course(t, v, at, KNOTS) for t, v in S["heart"]], 1) if FINE else course(*S["heart"][0], at, -8, 30, 9)}
    for k in S:
        if k != "heart": o[k] = np.concatenate([course(t, v, at, *DELAYS[k]) for t, v in S[k]], 1)
    o["body"] = np.concatenate(list(o.values()), 1); return o
def glob7(r):
    """global signal at delays of -3 to 3 volumes"""
    y = r["Ynb"][:, 6].astype(float); N = len(y); return {"g1": y[FIRST:, None], "g7": np.stack([y[np.clip(np.arange(FIRST, N) + k, 0, N - 1)] for k in range(-3, 4)], 1)}
def published(r):
    """the reference of the paper: heart rate through the curve of Kassinopoulos and Mitsis 2019, the same for all signals"""
    g, h = rate(r); x = np.convolve(h - h[g >= 0].mean(), CURVES["kassinopoulos2019"])[:len(h)]; return np.repeat(np.interp(np.arange(FIRST, len(r["Ynb"])) * r["tr"], g, x)[:, None], 7, 1)
def orth(X): X = np.c_[np.ones(len(X)), (X - X.mean(0)) / (X.std(0) + 1e-9)]; u, s, _ = np.linalg.svd(X, full_matrices=False); return u[:, s > s[0] * 1e-6]
def get(kind, Y):
    """versus.read, and swap:DIR for the folders of ../swap/swap.py"""
    if not kind.startswith("swap:"): return read(kind, Y)
    return {(f.stem.replace("loso_", ""), n): z[n] for f in sorted(Path(kind[5:]).glob("*.npz")) for z in [np.load(f)] for n in z.files if n in Y}
def fit(X, n): return X if len(X) == n else np.vstack([X] * (1 + n // len(X)))[:n]
def less(x, Q): d = x - Q @ (Q.T @ x); d[:, d.std(0) < 1e-4 * x.std(0)] = 0; return d      # a prediction that lies among the regressors leaves nothing: r = 0
def band(x, tr, lo, hi): f = np.fft.rfftfreq(len(x), tr); F = np.fft.rfft(x - x.mean(0), axis=0); F[(f < lo) | (f >= hi)] = 0; return np.fft.irfft(F, len(x), axis=0)
if __name__ == "__main__":
    set_, out = sys.argv[1:3]; runs = {r["run"]: r for r in runs_of(set_, ["cf2"])}; Y = {n: r["Ynb"][FIRST:].astype(float) for n, r in runs.items()}; M = {a.split("=", 1)[0]: get(a.split("=", 1)[1], Y) for a in sys.argv[3:] if "=avg:" not in a}
    for a in sys.argv[3:]:                                                       # NAME=avg:x+y+z: the average of predictions brought to the same size, as in ../model/average.py
        if "=avg:" in a: q = [M[x] for x in a.split("=avg:")[1].split("+")]; M[a.split("=")[0]] = {i: np.mean([zs(np.asarray(x[i], float)) for x in q], 0) for i in q[0] if all(i in x for x in q)}
    if MINVOL: Y = {n: y for n, y in Y.items() if len(y) >= MINVOL}; M = {m: {i: p for i, p in P.items() if i[1] in Y} for m, P in M.items()}
    if FINE: M["curve"] = {i: published(runs[i[1]]) for i in next(iter(M.values()))}
    ids = sorted(set.intersection(*[set(m) for m in M.values()])); names = sorted({n for _, n in ids}); lost = {}
    R = {}
    for n in names:
        try: R[n] = {**regressors(runs[n]), **glob7(runs[n])}
        except Exception as e: lost[n] = repr(e)[:120]
    if FINE:                                                                     # the predictions of the models that see only the body, from weights of other people
        own = {n: {m: np.asarray(next(p for (_, q), p in M[m].items() if q == n), float) for m in ("heart", "all") if m in M} for n in R}
        for n, x in R.items():
            part = [k for k in x if k not in ("body", "g1", "g7")]; new = {"heart, splines": x["heart"], "body, splines": x["body"], "heart": np.c_[x["heart"], own[n]["heart"]]} | {k: x[k] for k in part if k != "heart"}
            new["body"] = np.c_[tuple([x["body"]] + list(own[n].values()))]; R[n] = new | {k: x[k] for k in ("g1", "g7")}
    names = [n for n in names if n in R]; ids = [i for i in ids if i[1] in R]; U = sorted({person(n) for n in names}); nxt = {u: U[(k + 1) % len(U)] for k, u in enumerate(U)}; far = {n: next(q for q in names if person(q) == nxt[person(n)]) for n in names}; kinds = list(dict.fromkeys(k for n in names for k in R[n])); print(set_, len(U), "people", len(names), "scans", kinds, "without regressors", lost, flush=True)
    H = {"as measured": {n: None for n in names}}
    for k in kinds:
        ok = [n for n in names if k in R[n]]; H[k] = {n: orth(R[n][k]) for n in ok}; H["other|" + k] = {n: orth(fit(R[far[n]][k], len(Y[n]))) for n in ok if k in R[far[n]]}
    H["body+g7"] = {n: orth(np.c_[R[n]["body"], R[n]["g7"]]) for n in names}; H["other|body, own g7"] = {n: orth(np.c_[fit(R[far[n]]["body"], len(Y[n])), R[n]["g7"]]) for n in names}; D = {}
    ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); a = next(iter(M))
    def table(tag, f, ok, cols):
        T = {}
        for m, P in M.items():
            d = {}
            for s, n in ids:
                if n in ok: d.setdefault(person(n), {}).setdefault(n, []).append(f(np.asarray(P[s, n], float), n))
            T[m] = {q: np.mean([np.mean(v, 0) for v in d[q].values()], 0) for q in sorted(d)}
        x = {m: np.array([np.mean(v[:cols]) for v in t.values()]) for m, t in T.items()}; D[tag] = {m: {q: np.round(v, 5).tolist() for q, v in t.items()} for m, t in T.items()}; line = f"  {tag:22s} n {len(x[a]):3d} "
        for m, v in x.items(): line += f"| {m} {v.mean():.3f} [{v.mean() - ci(v):.3f}, {v.mean() + ci(v):.3f}] {(v > 0).sum()}" + ("" if m == a else f" ({(x[a] - v).mean():+.3f} [{(x[a] - v).mean() - ci(x[a] - v):+.3f}, {(x[a] - v).mean() + ci(x[a] - v):+.3f}] {(x[a] > v).sum()} up) ")
        print(line, flush=True)
    for tag, Q in H.items(): c = 6 if "g1" in tag or "g7" in tag else 7; table(tag, lambda p, n, Q=Q: corr(p, Y[n])[:7] if Q[n] is None else corr(less(p, Q[n]), less(Y[n], Q[n])), Q, c)
    if FINE:
        from scipy.signal import butter, sosfiltfilt
        Q = H["body"]; table("semi|body", lambda p, n: corr(less(p, Q[n]), Y[n]), names, 7); Q7 = H["body+g7"]; table("semi|body+g7", lambda p, n: corr(less(p, Q7[n]), Y[n]), names, 6)
        table("smooth", lambda p, n: corr(sosfiltfilt(butter(5, .15, fs=1 / runs[n]["tr"], output="sos"), p, axis=0), Y[n]), names, 7)
    for lo, hi in ((0., .02), (.02, .05), (.05, .15)): table(f"{lo:g}-{hi:g} Hz", lambda p, n, lo=lo, hi=hi: corr(band(p, runs[n]["tr"], lo, hi), band(Y[n], runs[n]["tr"], lo, hi)), names, 7)
    dims = {k: int(np.median([q.shape[1] - 1 for q in v.values() if q is not None])) for k, v in H.items() if k != "as measured"}; json.dump(dict(set=set_, signals=SIG, regressors=dims, without=lost, r=D), open(out, "w")); print("columns taken out", dims)
