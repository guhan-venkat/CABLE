"""Which scalp EEG goes with each fMRI signal: once with the signal CABLE predicts for a person it never saw, once with the measured signal.

    python maps.py SET PRED_DIR OUT_DIR        SET: C1a (NeuroBOLT data, 22 people) | C3 (ds003768 rest, 32 people)
                                               writes OUT_DIR/maps_SET.npz (one map per person, signal and arm) and OUT_DIR/control_SET.npz (ten maps per person with other people's signals)

The weights of a linear model do not say which EEG goes with its output, because the inputs are correlated (Haufe et al. 2014). The correlation of the output
with every input does. For every test scan and every signal: Pearson r over volumes (12 to the end) between the signal and the log power of each of 26 channels x 22 bands
of 2 Hz (family cf2: windows of 2 s, no alignment, no scaling) in the row that lies 0 to 30 rows (0 to 24 s) before the volume's own row (cablea.vols).
Rows without usable EEG are left out, lag by lag. Fisher z, mean over the scans of a person. People are the units of everything that follows (stats.py).

Lag l in rows: the 2 s window ends on average 0.8 l - 0.4 s before the volume's trigger, so its middle lies 0.8 l + 0.6 s before the trigger and, because slices are
timed to the middle of the volume, 0.8 l + 0.6 + TR / 2 s before the moment the volume stands for. That number is `delay`.

Arms, each with seven columns (cuneus, Heschl, MFG anterior, precuneus anterior, putamen, thalamus, global):
  pred      CABLE, average of twelve members, trained on other people          real      measured fMRI, as scored
  nostate   the same without the alertness term                                left      measured minus predicted, both in units of the standardized signal: what the model does not read
  pred_in, real_in      the six regions after their own global signal is regressed out (column 7 empty)
EEG variants: raw (main); flat: polynomials of time up to order 4 removed from the log power, as they are from the fMRI; rel: log power minus the channel's mean over all 22 bands, so that a
change in loudness of all bands together is gone; body: partial correlation, heart rate, its spread and (ds003768) head movement removed from both sides, each with smooth lags from 4 s after to
24 s before the volume; sham: the same with the heart and the movement of the next person, which must change nothing; heart (ds003768 only): body without the movement, to compare with
NeuroBOLT, where movement is not known and body means the heart alone."""
import os, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import cablea, heart
LAGS, DONORS = np.arange(0, 31), 10; ARMS = ["pred", "real", "nostate", "left", "pred_in", "real_in"]

def predictions(d):
    """test predictions of every scan, each from the one split that left its person out"""
    out = {}
    for f in sorted(Path(d).glob("*.npz")):
        z = np.load(f)
        for k in z.files:
            a = k.split("|")
            if a[0] in ("ens", "nostate"): assert (a[0], a[1]) not in out, k; out[a[0], a[1]] = z[k].astype(np.float64)
    return out
def resid(Y, C): C = np.c_[np.ones(len(C)), C]; return Y - C @ np.linalg.lstsq(C, Y, rcond=None)[0]
def without_global(Y): return np.c_[resid(Y[:, :6], Y[:, 6:]), np.full(len(Y), np.nan)]
def flat(X, ok):
    """log power without its slow course: polynomials of time up to order 4, fitted on the usable rows"""
    P = np.polynomial.legendre.legvander(np.linspace(-1, 1, len(X)), 4); return X - P @ np.linalg.lstsq(P[ok], X[ok], rcond=None)[0]
def rel(X): P = X.reshape(len(X), 26, 22); return (P - P.mean(2, keepdims=True)).reshape(len(X), -1)
def body(r, row, move=True):
    """volumes x smooth lags of heart rate, spread of the beat intervals and, where known, head movement"""
    x = heart.rows(r)[:, :2]
    if move and r["set"] == "rest": s, k = r["run"].split("-scan"); fd = np.load(f"/data/fmri2/rest/sub-{s[3:]}-run{int(k)}.npz")["fd"]; fd = np.log(fd[np.clip((np.arange(len(x)) * .8 / r["tr"]).astype(int), 0, len(fd) - 1)] + .02); x = np.c_[x, fd]
    x = cablea.zs(x); l = np.arange(-5, 31); w, V = np.linalg.eigh(np.exp(-.5 * ((l[:, None] - l[None]) * .8 / 3.) ** 2)); B = V[:, w > .02 * w.max()]; return np.einsum("nlk,lb->nkb", x[np.clip(row[:, None] - l[None], 0, len(x) - 1)], B).reshape(len(row), -1)
def scan_maps(X, ok, row, Y, C=None):
    """z of r between every column of Y and every channel x band, for every lag: columns x 26 x 22 x lags. C: covariates taken out of both sides"""
    out = np.full((Y.shape[1], X.shape[1], len(LAGS)), np.nan)
    for q, l in enumerate(LAGS):
        i = row - l; use = (i >= 0) & ok[np.maximum(i, 0)]; x, y = X[i[use]], Y[use]
        if C is None: x, y = x - x.mean(0), y - y.mean(0)
        else: x, y = resid(x, C[use]), resid(y, C[use])
        with np.errstate(invalid="ignore", divide="ignore"): out[:, :, q] = np.arctanh((y.T @ x) / np.sqrt((y ** 2).sum(0)[:, None] * (x ** 2).sum(0)[None]))
    return out.reshape(Y.shape[1], 26, 22, len(LAGS))

if __name__ == "__main__":
    set_, d, out = sys.argv[1:4]; t0 = time.time(); runs = cablea.runs_of(set_, ["cf2"]); P = predictions(d); print(set_, len(runs), "scans,", len(P) // 2, "with predictions", flush=True)
    assert {r["run"] for r in runs} == {k[1] for k in P}; people = sorted({r["sub"] for r in runs}); by = {p: [r for r in runs if r["sub"] == p] for p in people}; tr = runs[0]["tr"]; assert all(r["tr"] == tr for r in runs); Y = {}
    for r in runs: v, row = cablea.vols(r); n = r["run"]; Y[n] = dict(row=row, real=cablea.zs(r["Ynb"][v].astype(np.float64)), pred=P["ens", n], nostate=P["nostate", n]); assert len(Y[n]["pred"]) == len(v), (n, len(v), Y[n]["pred"].shape)
    M = {(e, a): [] for e in ("raw", "flat", "rel", "body", "sham") + (("heart",) if set_ == "C3" else ()) for a in ARMS}; C = {(a, k): [] for a in ("pred", "real") for k in range(DONORS)}; R, A, used = [], [], []
    for ip, p in enumerate(people):
        acc = {k: [] for k in M}; ac = {k: [] for k in C}; rr, al = [], []
        for ir, r in enumerate(by[p]):
            X = r["cf2"].astype(np.float64); ok = r["valid"]; y = Y[r["run"]]; row = y["row"]; assert np.isfinite(X[ok]).all(); X = np.where(ok[:, None], X, 0); rr.append(cablea.corr(y["pred"], y["real"])); used.append(ok[row].mean()); al.append(cablea.alertness(r)[np.maximum(row - 1, 0)].mean())
            S = np.concatenate([y["pred"], y["real"], y["nostate"], y["real"] - y["pred"], without_global(y["pred"]), without_global(y["real"])], 1)
            o = by[people[(ip + 1) % len(people)]]; o = o[min(ir, len(o) - 1)]; sham = body(o, Y[o["run"]]["row"]); sham = sham[np.arange(len(row)) % len(sham)]
            for e, Z, cv in (("raw", X, None), ("flat", flat(X, ok), None), ("rel", rel(X), None), ("body", X, body(r, row)), ("sham", X, sham)) + ((("heart", X, body(r, row, False)),) if set_ == "C3" else ()):
                m = scan_maps(Z, ok, row, S, cv)
                for q, a in enumerate(ARMS): acc[e, a].append(m[7 * q:7 * q + 7])
            for k in range(DONORS):                                       # the k-th person after this one, same scan number if there is one
                o = by[people[(ip + 1 + k) % len(people)]]; o = Y[o[min(ir, len(o) - 1)]["run"]]; n = min(len(row), len(o["row"])); m = scan_maps(X, ok, row[:n], np.concatenate([o["pred"][:n], o["real"][:n]], 1)); ac["pred", k].append(m[:7]); ac["real", k].append(m[7:])
        for k in M: M[k].append(np.mean(acc[k], 0))
        for k in C: C[k].append(np.mean(ac[k], 0))
        R.append(np.mean(rr, 0)); A.append(np.mean(al)); print(p, len(by[p]), "scans, r", R[-1].round(2), "alertness", round(float(A[-1]), 2), f"{time.time() - t0:.0f}s", flush=True)
    R = np.array(R); print("r of the predictions, mean of 7 signals:", round(float(R.mean()), 4), "| by signal", R.mean(0).round(3), "| usable rows", round(float(np.mean(used)), 4), "| covariates of the body arm", body(r, row).shape[1])
    head = dict(people=np.array(people), scans=np.array([len(by[p]) for p in people]), lag_s=LAGS * .8, delay=LAGS * .8 + .6 + tr / 2, r=R, alert=np.array(A)); Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(f"{out}/maps_{set_}.npz", **head, **{f"{e}|{a}": np.array(v, np.float32) for (e, a), v in M.items()}); np.savez(f"{out}/control_{set_}.npz", **head, **{f"{a}|{k}": np.array(v, np.float16) for (a, k), v in C.items()}); print("DONE", set_, f"{time.time() - t0:.0f}s")
