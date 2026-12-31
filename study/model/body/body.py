"""Breathing and the eye as further inputs, NATVIEW only (the one set with a belt and an eye tracker), on the 0.8 s grid of the EEG features.

    python body.py PHYSIO_DIR OUTDIR PROCS        writes OUTDIR/{run}.npz: breath (bins x 2), eye (bins x 2), and what the quality check needs
breath: log of the standard deviation of the belt over the last 6 s; breaths a minute from the last three breath intervals.
eye: log pupil area (median of the valid samples of the bin, last value kept while the eye is closed); share of the last 5 s without a pupil.
Time zero is the first scanner trigger. Every value at the end of a bin uses samples up to that moment only: causal filter, running mean and size over the last 20 s, a breath counts when the belt has crossed its running mean by a fifth of its running size."""
import sys, re, gzip, json
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
BIN = .8
def table(f): return np.array([[np.nan if x in ("n/a", "", "NaN", "nan") else float(x) for x in l.rstrip("\n").split("\t")] for l in gzip.open(f, "rt")], float)
def breath(t, x):
    sf = 62.5; ok = np.isfinite(x); x = np.interp(np.arange(0, t[ok][-1], 1 / sf), t[ok], x[ok]); sos = butter(2, 1., fs=sf, output="sos"); y = sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]
    c1, c2 = np.r_[0, np.cumsum(y)], np.r_[0, np.cumsum(y ** 2)]; i = np.arange(1, len(y) + 1)
    def stat(sec): a = np.maximum(i - int(sec * sf), 0); n = i - a; m = (c1[i] - c1[a]) / n; return m, np.sqrt(np.maximum((c2[i] - c2[a]) / n - m ** 2, 0))
    m, s = stat(20.); up, on = False, []
    for k in range(int(2 * sf), len(y)):
        if not up and y[k] > m[k] + .2 * s[k]: up = True; on.append(k / sf)
        elif up and y[k] < m[k] - .2 * s[k]: up = False
    on = np.array(on); d = np.diff(on); good = (d > 1) & (d < 15); e, d = on[1:][good], d[good]; s6 = stat(6.)[1]; n = int(len(y) / sf / BIN); o = np.full((n, 2), np.nan)
    for k in range(n):
        b = (k + 1) * BIN; j = min(int(b * sf) - 1, len(y) - 1); o[k, 0] = np.log(s6[j] + .01); q = d[(e <= b) & (e > b - 30)][-3:]; o[k, 1] = 60 / q.mean() if len(q) else np.nan
    return hold(o), on, float(np.mean(np.abs(x) > 9.95))
def eye(z):
    t, area, blink, vol = z[:, 0], z[:, 3], z[:, 8], z[:, 11]; v = np.where(np.diff(np.r_[0, np.nan_to_num(vol)]) > 0)[0]; t0 = t[v[0]]; t = t - t0; bad = ~(area > 0) | (blink > 0); w = 25; pad = np.convolve(bad, np.ones(2 * w + 1), "same") > 0      # .1 s around every loss
    n = int(t[-1] / BIN); o = np.full((n, 2), np.nan); f = np.searchsorted(t, (np.arange(n) + 1) * BIN - .1); a = np.searchsorted(t, np.arange(n) * BIN - .1); a5 = np.searchsorted(t, (np.arange(n) + 1) * BIN - 5.1)
    for k in range(n):
        q = ~pad[a[k]:f[k]]
        if q.sum() >= 50: o[k, 0] = np.log(np.median(area[a[k]:f[k]][q]))
        if f[k] > a5[k]: o[k, 1] = bad[a5[k]:f[k]].mean()
    return hold(o), t[v], float(bad.mean())
def hold(o):
    for c in range(o.shape[1]):
        ok = np.isfinite(o[:, c])
        if not ok.any(): o[:, c] = 0; continue
        o[:, c] = o[np.maximum.accumulate(np.where(ok, np.arange(len(o)), np.argmax(ok))), c]
    return o
def name(f):
    s, d, k = re.match(r"sub-(\d+)_ses-(\d+)_task-(.+?)_recording", f.name).groups(); return f"nat{int(s):02d}-scan{int(d)}-" + re.sub(r"_run-0?(\d+)", r"-\1", k)
def one(a):
    n, fs, out = a; r = {}
    try:
        if "respiratory" in fs: z = table(fs["respiratory"]); b, on, sat = breath(z[:, 0], z[:, 1]); g = table(fs["trigger"])[:, 0] if "trigger" in fs else np.zeros(1); g = g[np.r_[True, np.diff(g) > .5]]; r.update(breath=b, onsets=on, saturated=sat, trig=g)
    except Exception as e: r["breath_error"] = str(e)[:200]
    try:
        if "eyetracking" in fs: z = table(fs["eyetracking"]); e_, v, lost = eye(z); r.update(eye=e_, eyetrig=v, lost=lost)
    except Exception as e: r["eye_error"] = str(e)[:200]
    np.savez(Path(out) / f"{n}.npz", **r); return n, len(r.get("breath", [])), len(r.get("trig", [])), round(60 / np.median(np.diff(r["onsets"])), 1) if len(r.get("onsets", [])) > 3 else None, round(r.get("saturated", -1), 3), len(r.get("eye", [])), len(r.get("eyetrig", [])), round(r.get("lost", -1), 3), r.get("breath_error"), r.get("eye_error")
if __name__ == "__main__":
    import multiprocessing as mp
    D, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); Path(out).mkdir(parents=True, exist_ok=True); J = {}
    for f in sorted(Path(D).glob("*_physio.tsv.gz")): J.setdefault(name(f), {})[re.search(r"recording-(\w+)_physio", f.name).group(1)] = f
    with mp.get_context("spawn").Pool(procs) as pool:
        for x in pool.imap(one, [(n, fs, out) for n, fs in J.items()]): print(*x, flush=True)
    print("BODY_DONE", len(J), flush=True)
