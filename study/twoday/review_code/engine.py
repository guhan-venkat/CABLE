"""Reviewer's rebuild, step 2: population model, noise model and personal step, written from jne/model/SPEC.md (sections 3.5 to 3.7, 4, 6), in weight form (precision matrices) and not in the
volume form of the reviewed code. Nothing imported from the reviewed code. Known runs are chosen by the film table below, typed from the protocol."""
import json, numpy as np
from scipy.linalg import cho_factor, cho_solve, toeplitz
U = json.load(open("/data/code2/jne/twoday/runs_used.json")); RUNS = sorted(U["runs"]); TESTED = sorted(U["days"]); C3 = "/data/nat/cache3"
who = lambda r: r.split("-scan")[0]; ses = lambda r: int(r.split("-scan")[1][0]); task = lambda r: r.split("-scan")[1][2:]
FILM = {"checker": "checkerboard", "inscapes": "inscapes", "rest": None, "tp-1": "present", "tp-2": "present", "dme-1": "despicable", "dme-2": "despicable", "dmh-1": "despicable", "dmh-2": "despicable",
        "monkey1-1": "monkey1", "monkey1-2": "monkey1", "monkey2-1": "monkey2", "monkey2-2": "monkey2", "monkey5-1": "monkey5", "monkey5-2": "monkey5"}
assert all(task(r) in FILM for r in RUNS)
day_of = lambda q, k: [r for r in RUNS if who(r) == q and ses(r) == U["days"][q][k]]          # k = 0: day 1, k = 1: day 2
ok_pair = lambda test, known: known != test and (FILM[task(test)] is None or FILM[task(test)] != FILM[task(known)])
FOLD = {q: k for k in range(6) for q in TESTED[k::6]}
Y0 = {r: np.load(f"{C3}/{r}.npz")["Ynb"][12:].astype(np.float64) for r in RUNS}
std = lambda y: (y - y.mean(0)) / (y.std(0) + 1e-9)
def lag_basis(lags=np.arange(1, 31), sd=1.5):
    K = np.exp(-.5 * ((lags[:, None] - lags[None]) * .8 / sd) ** 2); w, V = np.linalg.eigh(K); k = w > w.max() * 1e-3; return V[:, k] * np.sqrt(w[k])
def design(z, n, B, lags=np.arange(1, 31), shift=0):
    """z: rows x components; volumes 12 to n - 1 of a scan with n volumes; shift: whole volumes by which the EEG is read later than it should be"""
    v = np.arange(12, n); row = np.clip(np.round((v + shift) * 2.1 / .8 - .5).astype(int), 0, None); row = np.minimum(row, len(z) - 1) if shift == 0 else row; i = row[:, None] - lags[None]; good = (i >= 0) & (i < len(z)); X = np.where(good[..., None], z[np.clip(i, 0, len(z) - 1)], 0.); return np.einsum("vlk,lb->vkb", X, B).reshape(len(v), -1)
class Fold:
    def __init__(s, Z, k, Y=None, lam=1000., rho=.3, shift=0, lags=np.arange(1, 31), sd=1.5, people_out=None):
        s.k, s.lam, s.rho = k, lam, rho; B = lag_basis(lags, sd); s.Y = Y or Y0; s.G = {r: design(Z[f"{k}|{r}"].astype(np.float64), len(s.Y[r]) + 12, B, lags, shift) for r in RUNS}; s.out = set(TESTED[k::6]) if people_out is None else set(people_out); s.train = sorted({who(r) for r in RUNS} - s.out); d = s.G[RUNS[0]].shape[1]; s.d = d; I = np.eye(d); s.Ls, s.cs = {}, {}
        for q in s.train:
            R = [r for r in RUNS if who(r) == q]; X = np.concatenate([s.G[r] - s.G[r].mean(0) for r in R]); y = np.concatenate([std(s.Y[r]) for r in R]); S = X.T @ X; f = cho_factor(lam * I + rho * S); s.Ls[q], s.cs[q] = cho_solve(f, S), cho_solve(f, X.T @ y)
        s.L = I + sum(s.Ls.values()); s.c = sum(s.cs.values()); s.w = np.linalg.solve(s.L, s.c); s.C = np.linalg.inv((s.L + s.L.T) / 2); res = []
        for q in s.train:
            v = s.without(q)
            for r in RUNS:
                if who(r) == q: p = s.G[r] @ v; res.append(std(s.Y[r]) - (p - p.mean(0)))
        s.noise = s.autocov(res); s._st = {}
    def without(s, q): return np.linalg.solve(s.L - s.Ls[q], s.c - s.cs[q]) if q in s.Ls else s.w
    def autocov(s, res):
        n = min(map(len, res)); c = np.zeros((n, res[0].shape[1]))
        for r in res:
            r = r - r.mean(0); m = len(r)
            for l in range(min(n, 90)): c[l] += (r[l:] * r[:m - l]).sum(0) / m / len(res)
        k = min(90, n); c[:k] *= (1 - np.arange(k) / k)[:, None]; c[k:] = 0; o = []
        for x in c.T: e = np.r_[x, 0, x[:0:-1]]; o.append(np.fft.irfft(np.maximum(np.fft.rfft(e).real, 1e-4), 2 * n)[:n])
        return np.array(o)
    def stat(s, r, n=None, turn=False, y=None, start=0):
        """what volumes start .. start + n of a run say about the weights: precision G'E^-1 G and G'E^-1 y for each signal. turn: fMRI turned by half a run against its EEG"""
        key = (r, n, turn, start) if y is None else None
        if key in s._st: return s._st[key]
        Yr = s.Y[r] if y is None else y; Yr = np.roll(Yr, len(Yr) // 2, axis=0) if turn else Yr; e = len(Yr) if n is None else start + n; X, t = s.G[r][start:e], std(Yr[start:e]); N = len(t); A, b = np.empty((t.shape[1], s.d, s.d), np.float32), np.empty((t.shape[1], s.d))
        for j in range(t.shape[1]):
            c = np.zeros(N); m = min(N, s.noise.shape[1]); c[:m] = s.noise[j][:m]; f = cho_factor(toeplitz(c) + 100., lower=True); Q = cho_solve(f, X); A[j] = X.T @ Q; b[j] = Q.T @ t[:, j]
        if key: s._st[key] = (A, b)
        return A, b
    def forget(s): s._st = {}
    def weights(s, stats, w=None, t2=1e-3, own=None):
        """posterior mean of the person's weights. own: prior N(0, own I) instead of the population"""
        w = s.w if w is None else w; P = np.eye(s.d) / own if own else np.linalg.inv(t2 * (s.C + s.rho * np.eye(s.d))); w = 0 * w if own else w; T = np.empty_like(w)
        for j in range(w.shape[1]):
            A = sum(x[0][j].astype(np.float64) for x in stats); b = sum(x[1][j] for x in stats); T[:, j] = w[:, j] + cho_solve(cho_factor(A + P, lower=True), b - A @ w[:, j])
        return T
def r7(p, y): p = p - p.mean(0); y = y - y.mean(0); return float(np.mean((p * y).sum(0) / np.sqrt((p * p).sum(0) * (y * y).sum(0) + 1e-30)))
def flip(d): d = np.asarray(d, float); n = len(d); S = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2. - 1; return float((np.abs(S @ d) >= abs(d.sum()) - 1e-12).mean())
def ci(x): from scipy.stats import t as T; x = np.asarray(x, float); h = T.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), x.mean() - h, x.mean() + h
def line(x): a, b, c = ci(x); return f"{a:+.4f} [{b:+.4f}, {c:+.4f}] p {flip(x):.5f} better {(np.asarray(x) > 0).sum()}/{len(x)}"
