"""Do the new files fit where the old ones were?  Keys, sizes, units, channel order, triggers and time zero (lag of the best agreement between old and new, 1 to 30 Hz, middle of the run).   python same768.py OLDDIR NEWDIR PROCS OUT.jsonl"""
import sys, os, glob, json
import numpy as np
from multiprocessing import Pool
from scipy.signal import butter, sosfiltfilt
S = butter(3, [1, 30], "band", fs=250, output="sos")
def one(a):
    f, g = a; s = os.path.basename(g)[:-4]
    try:
        o, w = np.load(f), np.load(g); x, y = o["eeg"], w["eeg"]; n = min(x.shape[1], y.shape[1]); q = slice(5000, n - 5000); u, v = (sosfiltfilt(S, z[:, q].astype(float), axis=1) for z in (x, y)); m = np.median(np.abs(u), 1, keepdims=True); u, v = np.clip(u, -5 * m, 5 * m), np.clip(v, -5 * m, 5 * m); L = range(-6, 7)
        c = np.array([[np.corrcoef(u[k, 10:-10], np.roll(v[k], l)[10:-10])[0, 1] for l in L] for k in (0, 5, 8, 9, 12, 18, 19, 26)]); c = np.nanmedian(c, 0)
        return dict(run=s, missing=sorted(set(o.files) - set(w.files)), extra=sorted(set(w.files) - set(o.files)), dtype=[str(x.dtype), str(y.dtype)], shape=[list(x.shape), list(y.shape)], fs=[float(o["sfreq"]), float(w["sfreq"])], channels=bool(list(o["channels"]) == list(w["channels"])), trig=[len(o["trig"]), len(w["trig"]), float(np.abs(o["trig"][:len(w["trig"])] - w["trig"][:len(o["trig"])]).max())], lag=int(L[int(c.argmax())]), r0=round(float(c[6]), 3), size=round(float(np.median(v.std(1) / u.std(1))), 3), size_old=float(np.median(u.std(1))), nan=int((~np.isfinite(y)).sum()))
    except Exception as e: return dict(run=s, error=repr(e))
if __name__ == "__main__":
    F = [(f"{sys.argv[1]}/{os.path.basename(g)}", g) for g in sorted(glob.glob(sys.argv[2] + "/*.npz"))]; F = [q for q in F if os.path.exists(q[0])]
    with Pool(int(sys.argv[3])) as p: R = p.map(one, F)
    open(sys.argv[4], "w").write("\n".join(json.dumps(r) for r in R) + "\n"); E = [r for r in R if "error" in r]; R = [r for r in R if "error" not in r]; from collections import Counter
    print(len(R), "pairs, errors", E[:3]); [print(k, Counter(json.dumps(r[k]) for r in R).most_common(6)) for k in ("missing", "extra", "dtype", "fs", "channels", "lag", "nan")]; print("length new - old:", Counter(r["shape"][1][1] - r["shape"][0][1] for r in R), "triggers new - old:", Counter(r["trig"][1] - r["trig"][0] for r in R), "largest trigger difference s:", max(r["trig"][2] for r in R)); v = sorted(r["r0"] for r in R); print("agreement at lag 0: lowest %.2f median %.2f; size new/old median %.2f" % (v[0], v[len(v) // 2], sorted(r["size"] for r in R)[len(R) // 2]))
    print("odd:", [r["run"] for r in R if abs(r["lag"]) > 0 or r["shape"][0] != r["shape"][1]])
