"""Three simple baselines for the fair comparison with CABLE. All are ridge regressions. They differ only in what goes in.

  morlet     Morlet energies of arXiv 2608.29304 v2 (appendix A): the 16 s of EEG before a volume, 8 bins of 2 s x 26 channels x 5 kernels = 1040 numbers
  vigilance  posterior alpha (9-13 Hz) minus theta (3-7 Hz) log power at 30 lags, 0.8 to 24 s. "alpha" and "theta" use one half of it alone.
             Optional, not in the default list: "alpha+theta" gives both halves their own weights (60 numbers)
  time       elapsed scan time only: Legendre polynomials 1 to 4 and log time. No EEG

Ridge: unpenalised intercept, one penalty per signal out of logspace(-2, 8, 31), chosen by Pearson r in 4 inner folds over training people.
Scaling: "train" = mean and SD of the training people. "runz" = running z-score from the scan's own past first, then "train".
The inner folds also choose the scaling, one per fit. Nothing is chosen on the person being predicted.
Scoring rule: targets Ynb, volumes 12 to the end, Pearson r per scan and signal, mean over 7 signals, scans averaged inside a person, then people.

  python simple.py dev OUT.json                         leave each of the 17 development people out in turn, score, write OUT.json
  python simple.py test SPLITS.json 'nb|loso_*' OUTDIR  save predictions to OUTDIR/MODEL/SPLIT.npz (scan: volumes 12 to the end x 7). Prints no score
  python simple.py cache SPLITS.json 'c3|*'             only build the Morlet energies (EEG only), kept in /data/bench/morlet
Options, after the other arguments: --models morlet,alpha+theta   --train-only (test mode: leave the validation people out; default: fit on train + val, as CABLE does)"""
import fnmatch, json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "8")
from pathlib import Path
import numpy as np
from scipy.fft import fft, ifft

EV = Path(os.environ.get("EVIDENCE", "/data/evidence")); B9 = EV / "bridge009"; CACHE = Path(os.environ.get("MORLET", "/data/bench/morlet"))      # one MORLET folder per version of the cleaned EEG
SETS = dict(nb=(Path("/data/evidence/neurobolt_data/EEG"), 2.1), c3=(B9 / "ds003768/nbfmt/EEG", 2.1), c4=(B9 / "ds000116/nbfmt/EEG", 2.0), ucl=(B9 / "ucl/nbfmt/EEG", 2.16))           # EEG folder, TR
WIN_S = int(os.environ.get("WIN_S", "16"))      # seconds of EEG before the volume for the Morlet energies; 16 as published, 24 is what CABLE uses
CH = "FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 FPZ FZ CZ PZ POZ OZ FT9 FT10 TP9 TP10".split()
POST = [CH.index(c) for c in "P3 P4 O1 O2 P7 P8 PZ POZ OZ".split()]
SIGNALS = ["cuneus", "heschl", "middle frontal", "precuneus", "putamen", "thalamus", "global"]
MODELS = ["morlet", "vigilance", "alpha", "theta", "time"]
HELD = {"sub07", "sub11", "sub16", "sub18", "sub21"}                      # untouched people: development mode never loads them
FIRST, FS, WIN, GRID = 12, 200, 200 * WIN_S, np.logspace(-2, 8, 31)

def person(scan): return scan.split("-scan")[0]
def zs(x): return (x - x.mean(0)) / (x.std(0) + 1e-12)
def files(set_, scan):
    """(file with the targets Ynb, file with the causal spectra, key of the spectra)"""
    if set_ == "nb": return B9 / f"mel/{scan}.npz", B9 / f"feat2/{scan}.npz", "cf2"
    d = B9 / dict(c3="ds003768", c4="ds000116", ucl="ucl")[set_] / "cache3"; p = d / f"{scan}.npz"; p = p if p.exists() else d / f"sub-{scan[3:5]}-run{int(scan[-2:])}.npz"
    return p, p, "v26_cf2"

# ------------------------------------------------------------------------------------------------------------- inputs
def eeg200(set_, scan):
    """26 x T microvolts at 200 Hz and the trigger sample of every volume. Steps of UnEBOLT's loader: resample, scalp channels, 0.5 Hz high-pass"""
    import mne
    raw = mne.io.read_raw_eeglab(SETS[set_][0] / f"{scan}_eeg.set", preload=True, verbose="ERROR")
    raw.pick(raw.ch_names[:26]); assert [c.replace("'", "").upper() for c in raw.ch_names] == CH, raw.ch_names
    raw.resample(FS, verbose="ERROR"); raw.filter(0.5, None, verbose="ERROR")
    on = np.array([o for o, d in zip(raw.annotations.onset, raw.annotations.description) if d.strip() == "R149"])
    return raw.get_data() * 1e6, np.round(on * FS).astype(int)

def kernels():
    """(half-length, complex Morlet kernel) for each frequency and number of cycles: zero mean, unit energy (as specified in appendix A.2 of the second version of the MEL preprint, arXiv:2608.29304v2)"""
    for f, q in ((2, 3), (6, 4), (10.5, 5), (21.5, 7), (37.5, 9)):
        s = q / (2 * np.pi * f); a = max(8, int(np.ceil(3.5 * FS * s))); t = np.arange(-a, a + 1) / FS
        u = np.exp(2j * np.pi * f * t - t ** 2 / (2 * s ** 2)); u -= u.mean(); yield a, u / np.sqrt((np.abs(u) ** 2).sum() + 1e-12)

def morlet(x, ev):
    """volumes x 1040 (2 s bin, channel, kernel). Each window is convolved alone, with zeros outside it, so no EEG after the volume enters.
    The paper gives no unit for log(1 + energy). Microvolts did better than 100 uV on development people (.336 against .315)"""
    N = 4096 if WIN_S == 16 else 8192; K = [(a, fft(u, N)) for a, u in kernels()]; assert all(WIN + 2 * a <= N for a, _ in K); nb = WIN_S // 2
    out = np.full((len(ev), nb, 26, 5), np.nan, np.float32); vol = np.where(ev >= WIN)[0]
    for v in np.array_split(vol, len(vol) // 32 + 1):
        w = np.stack([x[:, ev[k] - WIN:ev[k]] for k in v]); F = fft(w - w.mean(-1, keepdims=True), N)
        for j, (a, k) in enumerate(K): out[v, :, :, j] = np.log1p((np.abs(ifft(F * k)[..., a:a + WIN]) ** 2).reshape(len(v), 26, nb, 400).mean(-1)).transpose(0, 2, 1)
    return out.reshape(len(ev), -1)

def cache_one(a):
    set_, scan = a; p = CACHE / set_ / f"{scan}.npz"; tmp = p.with_suffix(f".{os.getpid()}.tmp.npz"); np.savez(tmp, g=morlet(*eeg200(set_, scan))); os.replace(tmp, p); return scan
def cache(set_, scans, procs=8):
    import multiprocessing as mp
    (CACHE / set_).mkdir(parents=True, exist_ok=True); todo = [(set_, s) for s in scans if not (CACHE / set_ / f"{s}.npz").exists()]; t = time.time()
    if todo:
        with mp.get_context("spawn").Pool(min(procs, len(todo))) as pool: n = len(list(pool.imap_unordered(cache_one, todo)))
        print(f"cached Morlet energies of {n} {set_} scans in {time.time() - t:.0f} s", flush=True)

def runz(X):
    """z-score every column with the mean and SD of its past, current row included. Empty rows stay empty"""
    ok = np.isfinite(X).all(1); x = X[ok]; n = np.arange(1, len(x) + 1)[:, None]; m = np.cumsum(x, 0) / n
    z = (x - m) / (np.sqrt(np.maximum(np.cumsum(x ** 2, 0) / n - m ** 2, 0)) + 1e-9); z[:2] = 0; Z = np.full_like(X, np.nan); Z[ok] = z; return Z

def design(model, set_, scan, n):
    """{scaling: volumes x features}. Volumes without a full history are NaN"""
    t = np.arange(n) * SETS[set_][1]
    if model == "morlet": X = np.load(CACHE / set_ / f"{scan}.npz")["g"].astype(float); return dict(train=X, runz=runz(X))
    if model == "time": X = np.c_[np.polynomial.legendre.legvander(2 * t / t[-1] - 1, 4)[:, 1:], np.log(np.maximum(t, 1))]; X[:FIRST] = np.nan; return dict(train=X)
    _, p, key = files(set_, scan); x = np.load(p)[key].astype(float); ok = np.isfinite(x).all(1)
    i = np.maximum.accumulate(np.where(ok, np.arange(len(x)), 0)); i[:np.argmax(ok)] = np.argmax(ok); P = x[i].reshape(len(x), 26, 22)[:, POST]     # gaps hold the last valid value
    alpha, theta = P[:, :, 4:6].mean((1, 2)), P[:, :, 1:3].mean((1, 2)); d = dict(vigilance=alpha - theta, alpha=alpha, theta=theta)                  # 2 Hz bins from 1 Hz
    row = np.round(t / .8 - .5).astype(int); lag = lambda x: np.stack([np.where(row >= l, x[np.maximum(row - l, 0)], np.nan) for l in range(1, 31)], 1)   # CABLE's rows and lags
    return {k: np.concatenate([lag(f(d[m][:, None])[:, 0]) for m in model.split("+")], 1) for k, f in (("train", lambda x: x), ("runz", runz))}

# -------------------------------------------------------------------------------------------------------------- ridge
def stats(X, Y): ok = np.isfinite(X).all(1); x, y = X[ok], Y[ok]; return len(x), x.sum(0), x.T @ x, y.sum(0), x.T @ y
def solve(parts):
    """eigenbasis of the standardised training features, from the summed statistics of the training scans"""
    n, mx, xx, my, xy = (sum(p[i] for p in parts) for i in range(5)); mu = mx / n; C = xx - n * np.outer(mu, mu)
    sd = np.sqrt(np.maximum(np.diag(C), 0) / n); sd[sd < 1e-6] = 1; e, V = np.linalg.eigh(C / sd[:, None] / sd); return mu, sd, my / n, np.maximum(e, 0), V, V.T @ ((xy - np.outer(mu, my)) / sd[:, None])
def predict(X, path, lam): mu, sd, ym, e, V, Q = path; return (X - mu) / sd @ (V @ (Q / (e[:, None] + lam))) + ym
def curve(X, Y, path):
    """Pearson r on one scan for every penalty and signal (31 x 7)"""
    mu, sd, _, e, V, Q = path; W = (Q[:, None] / (e[:, None, None] + GRID[:, None])).reshape(len(e), -1)
    return (zs(((X - mu) / sd @ V @ W).reshape(len(X), len(GRID), -1)) * zs(Y)[:, None]).mean(0)

def load(model, set_, scans):
    if model == "morlet": cache(set_, scans)
    Y = {s: np.load(files(set_, s)[0])["Ynb"].astype(float) for s in scans}; D = {s: design(model, set_, s, len(Y[s])) for s in scans}
    assert all(np.isfinite(X[FIRST:]).all() for d in D.values() for X in d.values()); return Y, D, {s: {k: stats(X, Y[s]) for k, X in D[s].items()} for s in scans}

def fit(Y, D, S, train, test):
    """returns the scaling chosen inside the training people, and for each scaling the penalties and the test predictions (volumes 12 to the end)"""
    people = sorted({person(s) for s in train}); assert not set(people) & {person(s) for s in test}; fold = {p: i % 4 for i, p in enumerate(people)}; inner, out = {}, {}
    for k in D[train[0]]:
        r = {p: [] for p in people}
        for f in range(4):
            path = solve([S[s][k] for s in train if fold[person(s)] != f])
            for s in train:
                if fold[person(s)] == f: r[person(s)].append(curve(D[s][k][FIRST:], Y[s][FIRST:], path))
        m = np.mean([np.mean(v, 0) for v in r.values()], 0); lam = GRID[m.argmax(0)]; path = solve([S[s][k] for s in train]); inner[k] = m.max(0).mean()
        out[k] = dict(penalty=lam, P={s: predict(D[s][k][FIRST:], path, lam).astype(np.float32) for s in test})
    return max(inner, key=inner.get), out

# --------------------------------------------------------------------------------------------------------------- modes
def table(R):
    """{scan: 7 r} to the scoring rule"""
    d = {}
    for s, r in R.items(): d.setdefault(person(s), []).append(r)
    d = {p: np.mean(v, 0) for p, v in d.items()}; return dict(mean=round(float(np.mean(list(d.values()))), 4), people={p: round(float(v.mean()), 4) for p, v in d.items()}, signals=dict(zip(SIGNALS, np.mean(list(d.values()), 0).round(4).tolist())))

def dev(out, models):
    scans = [s for s in sorted(p.stem for p in (B9 / "mel").glob("*.npz")) if person(s) not in HELD]; people = sorted({person(s) for s in scans}); assert len(people) == 17; res = {}
    for m in models:
        t = time.time(); Y, D, S = load(m, "nb", scans); F = {p: fit(Y, D, S, [s for s in scans if person(s) != p], [s for s in scans if person(s) == p]) for p in people}
        r = lambda k: {s: (zs(P) * zs(Y[s][FIRST:])).mean(0) for p in people for s, P in F[p][1][k or F[p][0]]["P"].items()}; ks = list(D[scans[0]])
        res[m] = dict(table(r(None)), scans={s: v.round(4).tolist() for s, v in r(None).items()}, chosen_scaling={p: F[p][0] for p in people}, penalty={p: [float(f"{a:.3g}") for a in F[p][1][F[p][0]]["penalty"]] for p in people}, fixed_scaling={k: table(r(k)) for k in ks})
        print(f"{m:10s} {res[m]['mean']:.4f}  people above 0: {sum(v > 0 for v in res[m]['people'].values())}/17  | " + "  ".join(f"{k} {res[m]['fixed_scaling'][k]['mean']:.4f} (chosen {sum(F[p][0] == k for p in people)}/17)" for k in ks) + f"  | {time.time() - t:.0f} s", flush=True)
    Path(out).write_text(json.dumps(dict(rule="17 development people, each left out in turn; targets Ynb, volumes 12 to 574; Pearson r per scan and signal, mean over 7, scans inside a person, then people", signals=SIGNALS, models=res), indent=1))

def test(splits, pattern, out, models, train_only, only_cache=False):
    sp = {k: v for k, v in json.loads(Path(splits).read_text()).items() if fnmatch.fnmatchcase(k, pattern)}; assert sp, f"no split matches {pattern}"
    for set_ in sorted({k.split("|")[0] for k in sp}):
        mine = {k: v for k, v in sp.items() if k.startswith(set_ + "|")}; scans = sorted({s for v in mine.values() for part in ("train", "val", "test") for s in v[part]})
        if only_cache: cache(set_, scans); continue
        for m in models:
            t = time.time(); Y, D, S = load(m, set_, scans); d = Path(out) / m; d.mkdir(parents=True, exist_ok=True)
            for k, v in mine.items():
                tr = v["train"] + ([] if train_only else v["val"]); best, F = fit(Y, D, S, tr, v["test"]); f = d / f"{k.replace('|', '_')}.npz"; np.savez(f, **F[best]["P"])
                f.with_suffix(".json").write_text(json.dumps(dict(split=k, model=m, scaling=best, penalty=F[best]["penalty"].tolist(), fitted_on=tr)))
            print(f"saved {len(mine)} {set_} splits of {m} in {d}, {time.time() - t:.0f} s", flush=True)

if __name__ == "__main__":
    a = sys.argv[1:]; only = "--train-only" in a; models = a[a.index("--models") + 1].split(",") if "--models" in a else MODELS; assert set("+".join(models).split("+")) <= set(MODELS)
    if a[0] == "dev": dev(a[1], models)
    elif a[0] == "test": test(a[1], a[2], a[3], models, only)
    elif a[0] == "cache": test(a[1], a[2], None, models, only, True)
    else: raise SystemExit(__doc__)
