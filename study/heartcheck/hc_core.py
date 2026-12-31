"""Clean-room rebuild of the heart input and of the joint linear model, written from paper/sections/methods.tex before any code of the heart was opened.
EEG inputs: the saved features, turned into the maps G as in jne/model/SPEC.md (that part was rebuilt on its own before, jne/audit/cleanroom). My choices where the text is silent are in BEFORE.txt."""
import json, os
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.signal import butter, lfilter
from scipy.sparse.linalg import eigsh

EV = Path(os.environ.get("EVIDENCE", "/data/evidence")) / "bridge009"
FOLDS = Path(os.environ.get("FOLDS", "/data/code/bridge009/results"))
OUT = Path("/data/out/heartcheck")
DT, FIRST, RHO, N0 = 0.8, 12, 0.3, 1000.0
TRS = dict(nb=2.1, rest=2.1, ucl=2.16, nat=2.1)
HELD = ("sub07", "sub11", "sub16", "sub18", "sub21")
GS, LAMS, HS = (0.0, 0.15, 0.3, 0.6), (1e3, 3e3, 1e4, 3e4), (3.0, 10.0, 30.0, 100.0)
MEMBERS = {"m01": ("fa_cf2", "rc_cc7_2"), "m02": ("fa_cf2", "ea_cc7_2"), "m03": ("ea_cf2", "rc_cc7_2"), "m04": ("fa_cf4", "rc_cc7_4"), "m05": ("fa_cf2_s2",), "m06": ("ea_cf2", "ea_cc7_2"),
           "m07": ("fa1_cf4",), "m08": ("ea_cf4", "ea_cc7_4"), "m09": ("cf2", "cc7_2"), "m10": ("cf4", "cc7_4"), "m11": ("cf2",), "m12": ("cc7_2",)}


# ------------------------------------------------------------------ scans
def scans(d):
    """list of scans of one data set: dict(set, run, sub, tr, file, prefix)"""
    if d == "nb":
        return [dict(set=d, run=f.stem, sub="nb:" + f.stem[:5], tr=TRS[d], file=f, prefix="") for f in sorted((EV / "feat2").glob("sub*.npz"))]
    root = EV / {"rest": "ds003768/cache3", "ucl": "ucl/cache3", "nat": "nat/cache3"}[d]
    names = set(json.loads((FOLDS / "c3_folds.json").read_text())["runs"]) if d == "rest" else None
    out = []
    for f in sorted(root.glob("*.npz")):
        n = f.stem
        if "-run" in n:
            s, r = n.split("-run")
            n = f"sub{int(s.split('-')[1]):02d}-scan{int(r):02d}"
        if names is None or n in names:
            out.append(dict(set=d, run=n, sub=f"{d}:{n.split('-scan')[0]}", tr=TRS[d], file=f, prefix="v26_"))
    assert names is None or len(out) == len(names)
    return out


def read(s, fams):
    """features (float64, rows x columns), rows with EEG, targets (volumes x 7)"""
    with np.load(s["file"], allow_pickle=False) as z:
        if s["set"] == "nb":
            with np.load(EV / f"cache/{s['run']}.npz") as c:
                n = len(c["valid"])
            with np.load(EV / f"mel/{s['run']}.npz") as c:
                y = c["Ynb"].astype(np.float64)
        else:
            y = z["Ynb"].astype(np.float64)
            n = len(z["valid"])
        f = {k: z[s["prefix"] + k][:n].astype(np.float64) for k in dict.fromkeys(tuple(fams) + ("cf2",))}
    return f, np.isfinite(f["cf2"]).all(1), y


def rows(s, n, nv):
    """grid row that holds the start of every scored volume; lag 1 is the row before it, which ends before the volume starts"""
    return np.clip(np.round(np.arange(FIRST, nv) * s["tr"] / DT - 0.5), 0, n - 1).astype(int)


# ------------------------------------------------------------------ EEG: saved features -> component scores (SPEC 3.1 to 3.4)
def ffill(x):
    i = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(len(x))[:, None], 0), 0)
    y = np.take_along_axis(x, i, 0)
    return np.where(np.isfinite(y), y, 0.0)


def run_std(x):
    n = np.arange(1, len(x) + 1)[:, None]
    x = x - x.mean(0)
    m = np.cumsum(x, 0) / n
    s = np.sqrt(np.maximum(np.cumsum(x * x, 0) / n - m * m, 0))
    z = np.where(s > 1e-9, (x - m) / np.maximum(s, 1e-9), 0.0)
    z[:2] = 0
    return z


HP = butter(2, 0.002 / 0.625, "high")


def eeg_inputs(f, valid, fams):
    xs = []
    for k in fams:
        x = f[k].copy()
        x[~valid] = np.nan
        xs.append(run_std(lfilter(*HP, run_std(ffill(x)), axis=0)))
    if len(xs) == 2:
        xs[1] *= np.sqrt(xs[0].shape[1] / xs[1].shape[1])
    return np.hstack(xs)


def scale_run(x, var0, n0=N0):
    """distance from the running mean in units of a running SD that starts from var0 with the weight of n0 grid points; clipped at 3 SD"""
    n = np.arange(1, len(x) + 1)[:, None]
    m = np.cumsum(x, 0) / n
    v = np.maximum(np.cumsum(x * x, 0) / n - m * m, 0)
    z = (x - m) / np.sqrt((n0 * var0 + n * v) / (n0 + n))
    z[:2] = 0
    return np.clip(z, -3, 3)


POST = [6, 7, 8, 9, 14, 15, 19, 20, 21]          # P3 P4 O1 O2 P7 P8 Pz POz Oz


def alertness(f, valid, tau=5.0):
    x = f["cf2"].copy()
    x[~valid] = np.nan
    x = ffill(x).reshape(len(x), 26, 22)[:, POST]
    d = x[:, :, 4:6].mean((1, 2)) - x[:, :, 1:3].mean((1, 2))
    a = np.exp(-DT / tau)
    return lfilter([1 - a], [1, -a], d) / (1 - a ** np.arange(1, len(d) + 1))


# ------------------------------------------------------------------ smooth functions of the delay
def lag_functions(scaled=True):
    l = np.arange(1, 31)
    e, u = np.linalg.eigh(np.exp(-0.5 * ((l[:, None] - l[None]) * DT / 1.5) ** 2))
    k = e > 1e-3 * e.max()
    assert k.sum() == 20
    return (u[:, k] * (np.sqrt(e[k]) if scaled else 1.0))[:, ::-1]


def lagged(z, row, B):
    """volumes x (columns of z times functions of the delay); 0 before the scan starts"""
    q = row[:, None] - np.arange(1, 31)[None]
    x = np.where((q >= 0)[..., None], z[np.maximum(q, 0)], 0.0)
    return np.einsum("vlc,lb->vcb", x, B, optimize=True).reshape(len(row), -1)


# ------------------------------------------------------------------ the heart (section "The heart as a second input")
def heart_numbers(t, n, delay=0.2, nbeat=4, win=12.0, least=3, floor=1e-3):
    """at the end of every grid step: heart rate over the last four beat intervals, log SD of the beat intervals of the last 12 s. A beat counts from 0.2 s after its R wave; intervals outside 0.4-1.8 s are left out"""
    t = np.sort(np.asarray(t, np.float64))
    d, e = np.diff(t), t[1:]
    ok = (d >= 0.4) & (d <= 1.8)
    d, e = d[ok], e[ok]
    g = (np.arange(n) + 1) * DT
    hi, lo = np.searchsorted(e, g - delay, "right"), np.searchsorted(e, g - win, "right")
    x = np.full((n, 2), np.nan)
    for i in range(n):
        if hi[i] >= nbeat:
            x[i, 0] = 60.0 / d[hi[i] - nbeat:hi[i]].mean()
        w = d[lo[i]:hi[i]]
        if len(w) >= least:
            x[i, 1] = np.log(max(w.std(), floor))
    return x


def hold(x):
    """last value held; NaN stays before the first value"""
    i = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(len(x))[:, None], -1), 0)
    return np.where(i >= 0, np.take_along_axis(x, np.maximum(i, 0), 0), np.nan)


def centred(x):
    """distance from the running mean, NaN before the first value"""
    ok = np.isfinite(x)
    return np.where(ok, x - np.cumsum(np.where(ok, x, 0), 0) / np.maximum(np.cumsum(ok, 0), 1), np.nan)


def heart_var(xs):
    """'the value in the training people': mean square of the centred numbers over all grid points of the training scans"""
    return np.nanmean(np.vstack([centred(x) ** 2 for x in xs]), 0)


def heart_z(x, var0):
    z = np.zeros_like(x)
    for j in range(x.shape[1]):
        ok = np.flatnonzero(np.isfinite(x[:, j]))
        if len(ok):
            z[ok[0]:, j] = scale_run(x[ok[0]:, j:j + 1], var0[j])[:, 0]
    return z


# ------------------------------------------------------------------ the linear model (equations 2 to 4)
def zs(y):
    return (y - y.mean(0)) / y.std(0)


def terms(X, y, lam, rho=RHO):
    """(lam I + rho S)^-1 S and (lam I + rho S)^-1 X'y for one person"""
    if len(X) <= X.shape[1]:
        M = rho * (X @ X.T)
        M[np.diag_indices_from(M)] += lam
        C = cholesky(M, lower=True, overwrite_a=True, check_finite=False)
        W = solve_triangular(C, X, lower=True, check_finite=False)
        return W.T @ W, W.T @ solve_triangular(C, y, lower=True, check_finite=False)
    S = X.T @ X
    M = rho * S
    M[np.diag_indices_from(M)] += lam
    c = cho_factor(M, lower=True, overwrite_a=True, check_finite=False)
    return cho_solve(c, S, check_finite=False), cho_solve(c, X.T @ y, check_finite=False)


def spd(A, b):
    return cho_solve(cho_factor(A, lower=True, check_finite=False), b, check_finite=False)


def fit_all(X, Y, person, lam, rho=RHO, inner=True):
    """X, Y: {scan: array} of the training scans (not yet centred). person: {scan: person}. Returns the weights from all people and, for every person, the weights fitted without them"""
    T = {}
    for p in sorted(set(person.values())):
        rr = [r for r in X if person[r] == p]
        T[p] = terms(np.vstack([X[r] - X[r].mean(0) for r in rr]), np.vstack([Y[r] for r in rr]), lam, rho)
    A = sum(t[0] for t in T.values())
    A[np.diag_indices_from(A)] += 1
    b = sum(t[1] for t in T.values())
    return spd(A, b), ({p: spd(A - t[0], b - t[1]) for p, t in T.items()} if inner else {})


# ------------------------------------------------------------------ score
def corr(p, y):
    p, y = p - p.mean(0), y - y.mean(0)
    d = np.sqrt((p * p).sum(0) * (y * y).sum(0))
    return np.where(d > 0, (p * y).sum(0) / np.where(d > 0, d, 1), 0.0)


def per_person(run_r, person):
    """{scan: r of the signals} -> {person: mean over signals, then scans}"""
    return {p: float(np.mean([np.mean(run_r[r]) for r in run_r if person[r] == p])) for p in sorted({person[r] for r in run_r})}


if __name__ == "__main__":                       # check of equation (3) against the plain Gaussian posterior of equation (2), and of the leave-one-out weights
    rng = np.random.default_rng(1)
    D, lam, rho, h = 7, 2.7, 0.3, 5.0
    per = {f"r{i}": f"p{i // 2}" for i in range(6)}
    X = {r: rng.normal(size=(12 + 3 * i, D)) * np.r_[np.ones(4), np.sqrt(h) * np.ones(3)] for i, r in enumerate(per)}
    Y = {r: rng.normal(size=(len(X[r]), 2)) for r in per}
    w, wo = fit_all(X, Y, per, lam, rho)
    def brute(leave=None):
        rr = [r for r in per if per[r] != leave]
        x = np.vstack([X[r] - X[r].mean(0) for r in rr]); y = np.vstack([Y[r] for r in rr]); q = np.concatenate([[per[r]] * len(X[r]) for r in rr])
        K = x @ x.T * (1 + rho * (q[:, None] == q[None])) + lam * np.eye(len(x))
        return x.T @ np.linalg.solve(K, y)
    print("equation (3) against the brute-force posterior: largest difference", abs(w - brute()).max(), "leave-one-out", max(abs(wo[p] - brute(p)).max() for p in wo))
    t = np.cumsum(np.r_[0.5, np.full(40, 1.0)]); x = heart_numbers(t, 60)
    print("steady heart at 60 per minute gives", x[-1], "first rows with a value", [int(np.flatnonzero(np.isfinite(x[:, j]))[0]) for j in (0, 1)])
