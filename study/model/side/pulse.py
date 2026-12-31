"""Exploration: size of the heartbeat artifact in the EEG, beat by beat, on ds003768 rest.   python pulse.py OUT PROCS
The artifact of beat k is compared with the mean artifact of the whole scan: gain = projection over 30 channels and one beat window; also per half of the head and the lag of best match. Nothing of the fMRI is read."""
import sys, os, numpy as np, multiprocessing as mp, json
from pathlib import Path
sys.path[:0] = ["/data/code/heartlib"]
import clean768 as c7
OUT = Path(sys.argv[1]); fs = c7.fs
def one(stem):
    o = OUT / f"{stem}.npz"
    if o.exists(): return stem, "there"
    X, names, pos = c7.read(stem, "/data/raw/"); C, ecg, rp, bad, log, k = c7.clean(X, names, pos, rounds=1); Y = k["Z"] - k["p"]; r, m0 = k["r"], k["m0"]; n = Y.shape[1]; H = int(round(.5 * np.median(np.diff(r)))); c = r + .21 * fs; ok = (c > H + 2) & (c < n - H - 3); c = c[ok]; tau = np.arange(-H, H + 1)
    good = np.array([x not in bad for x in c7.SCALP]); Y = c7.band(Y[good], 1., 12.); E = c7.cut(Y, c, tau); E = E - E.mean(2, keepdims=True); inside = (c > m0) & (c < m0 + C.shape[1]); v = np.sqrt((E ** 2).mean((0, 2))); u = inside & (v < 3 * np.median(v[inside]))
    M = np.median(E[:, u], 1); g = np.einsum("ckt,ct->k", E, M) / (M ** 2).sum(); L = range(-12, 13); xc = np.stack([np.einsum("ckt,ct->k", E[:, :, 20:-20], M[:, 20 + l:M.shape[1] - 20 + l]) for l in L], 1); lag = xc.argmax(1) - 12.
    run = np.stack([E[:, max(0, q - 7):q + 8].mean(1) for q in range(len(c))], 1); gl = np.einsum("ckt,ct->k", run, M) / (M ** 2).sum()
    np.savez(o, t=(r[ok] - m0) / fs, gain=g, slow=gl, lag=lag, size=v, template=M, loud=~u); return stem, len(c), "gain spread %.2f, beat to beat r %.2f" % (np.std(g[u]), np.corrcoef(g[u][1:], g[u][:-1])[0, 1])
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); runs = json.load(open("/data/folds2/c3_folds.json"))["runs"]; st = [f"sub-{int(n[3:5]):02d}_task-rest_run-{int(n.split('-scan')[1])}" for n in runs]
    with mp.get_context("spawn").Pool(int(sys.argv[2])) as pool:
        for x in pool.imap_unordered(one, st): print(*x, flush=True)
