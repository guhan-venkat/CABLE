"""Is the time axis of maps.py right, and are channels, bands and signals in the order the names say?   python axis.py nb|rest N_SCANS

1. A made-up fMRI signal: the log power at Pz, 9-11 Hz, in the 2 s whose middle lies exactly D0 seconds before the middle of the volume, cut from the raw file by own.py. It goes through scan_maps of maps.py. The peak at Pz, 9-11 Hz must stand at D0 on the axis `delay`.
2. The rows of the feature file against windows of the raw file that end at (row + 1) x 0.8 s + d: which d fits best?
3. Every column of the feature file against all 26 raw channels (names of the file) and all 22 bands; the seven targets against the raw table by name."""
import sys, os
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "theirs")]
import own, maps, cablea
set_, N = sys.argv[1], int(sys.argv[2]); S = dict(nb="C1a", rest="C3")[set_]; runs = cablea.runs_of(S, ["cf2"]); print(S, len(runs), "scans"); pick = runs[:: max(1, len(runs) // N)][:N]; CH = own.CH; pz = CH.index("Pz"); tr = 2.1; delay = maps.LAGS * .8 + .6 + tr / 2
assert cablea.TRS[runs[0]["set"]] == tr and maps.stats if hasattr(maps, "stats") else True
def cut(x, fs, mid): return own.power(x, fs, np.asarray(mid) - own.TR / 2, np.arange(len(mid)), 0.)
def peak(c): k = int(np.nanargmax(c)); d = 0. if k in (0, len(c) - 1) else .5 * (c[k - 1] - c[k + 1]) / (c[k - 1] - 2 * c[k] + c[k + 1]); return delay[k] + .8 * d
want = [3., 6., 9., 12.]; got, best, diag, bdiag, roi, off, lagmid = [], [], [], [], [], [], []
for r in pick:
    x, fs, trig, Y, cols = (own.load_nb if set_ == "nb" else own.load_rest)(r["run"]); v, row = cablea.vols(r); X = r["cf2"].astype(float); ok = r["valid"]; X = np.where(ok[:, None], X, 0); line = []
    for D0 in want:
        p, good = own.power(x, fs, trig, v, D0); y = p[:, 22 * pz + 4]; y = np.where(good, y, np.nanmean(y)); m = maps.scan_maps(X, ok, row, y[:, None])[0, pz, 4]; line.append(peak(m)); 
        if D0 == 6.: lagmid.append(np.nanmax(m))
    got.append(line); T = np.arange(6, len(ok) - 6); T = T[ok[T]]; dd = np.arange(-1., 1.01, .05); c = []
    for d in dd: p, good = cut(x, fs, trig[0] + (T + 1) * .8 - 1. + d); c.append(np.corrcoef(p[good, 22 * pz + 4], X[T][good, 22 * pz + 4])[0, 1])
    best.append([dd[int(np.argmax(c))], max(c)]); p, good = cut(x, fs, trig[0] + (T + 1) * .8 - 1.); A = (p[good] - p[good].mean(0)) / p[good].std(0); B = X[T][good]; B = (B - B.mean(0)) / (B.std(0) + 1e-9); C = (B.T @ A / len(A)).reshape(26, 22, 26, 22)
    cc = np.einsum("abcb->ac", C) / 22; bb = np.einsum("abac->bc", C) / 26; diag.append((cc.argmax(1) == np.arange(26)).sum()); bdiag.append((bb.argmax(1) == np.arange(22)).sum()); off.append([np.diag(cc).min(), np.sort(cc, 1)[:, -2].max()]); y = own.seven(Y[: len(r["Ynb"])], cols); q = np.corrcoef(y.T, r["Ynb"].T)[:7, 7:]; roi.append([(q.argmax(1) == np.arange(7)).sum(), np.diag(q).min()])
got = np.array(got); np.set_printoptions(precision=3, suppress=True, linewidth=200)
print("1. made-up signal, delay put in", want, "-> peak found (mean over", len(got), "scans)", got.mean(0), "sd", got.std(0), "| height at 6 s: r", np.tanh(lagmid).round(2))
print("2. best shift of the raw window against 'ends at (row + 1) x 0.8 s', and r there:", np.array(best).round(3).tolist())
print("3. channels that fit their own name best, of 26:", diag, "| bands, of 22:", bdiag, "| smallest own r and largest r with another channel:", np.array(off).round(3).tolist()); print("   signals that fit their own name best, of 7, and smallest own r:", [(int(a), round(float(b), 4)) for a, b in roi])
