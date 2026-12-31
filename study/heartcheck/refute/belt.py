"""The belt signal itself on the 0.8 s grid (NATVIEW): forward band-pass .03 to .6 Hz, divided by its running size over the last 60 s; value and slope at the end of every bin. Also copies the unfiltered fMRI."""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np, gzip, re; from pathlib import Path
from scipy.signal import butter, sosfilt, sosfilt_zi
O = Path("/data/out/heartcheck/refute"); keep = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nat_runs.txt")).read().split()); S = {}
def name(f): s, d, k = re.match(r"sub-(\d+)_ses-(\d+)_task-(.+?)_recording", f.name).groups(); return f"nat{int(s):02d}-scan{int(d)}-" + re.sub(r"_run-0?(\d+)", r"-\1", k)
for f in sorted(Path("/data/nat/physio").glob("*respiratory_physio.tsv.gz")):
    n = name(f)
    if n not in keep: continue
    try:
        z = np.array([[np.nan if x in ("n/a", "", "NaN", "nan") else float(x) for x in l.rstrip("\n").split("\t")[:2]] for l in gzip.open(f, "rt")], float); t, x = z[:, 0], z[:, 1]; ok = np.isfinite(x); sf = 62.5; x = np.interp(np.arange(0, t[ok][-1], 1 / sf), t[ok], x[ok])
        s = butter(2, [.03, .6], btype="band", fs=sf, output="sos"); y = sosfilt(s, x - x[0], zi=sosfilt_zi(s) * 0)[0]; c = np.cumsum(np.r_[0, y ** 2]); i = np.arange(1, len(y) + 1); a = np.maximum(i - int(60 * sf), 0); y = y / (np.sqrt((c[i] - c[a]) / (i - a)) + 1e-3); m = int(len(y) / sf / .8); e = np.minimum(((np.arange(m) + 1) * .8 * sf).astype(int) - 1, len(y) - 1); w = int(.4 * sf)
        S[f"{n}|belt"] = np.clip(np.c_[y[e], (y[e] - y[np.maximum(e - w, 0)]) / .4], -8, 8).astype(np.float32)
    except Exception as ex: print(n, repr(ex)[:120])
R = 0
for n in keep:
    q = Path(f"/data/nat/raw7/{n}.npy")
    if q.exists(): S[f"{n}|raw"] = np.load(q).astype(np.float32); R += 1
np.savez(O / "nat_belt.npz", **S); print("belt", len([k for k in S if k.endswith("belt")]), "raw", R, "BELT_DONE")
