"""UCL set, EEG only. The recording as it stood before the authors' heartbeat step: raw 5 kHz file minus a volume-locked average
(31 volumes, no principal components), 90 Hz linear-phase low-pass, 250 Hz. Sample k of the result is sample k of the authors' export.
    python before.py PROCS [IDS]      -> UCL_HEART/before/{id}.npz  (names, x: 64 x T uV)"""
import glob, json, os, re, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from scipy.signal import firwin, fftconvolve
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
DIR = os.environ.get("UCL_HEART", "/data/heart"); OUT = DIR + "/before"; NV, L5 = 300, 10800
def shift(i):
    """raw sample (at 250 Hz) that is sample 0 of the export: 0 for whole recordings; person 32's export was cut out of a longer one,
    the time stamps of the two "New Segment" marks give the cut (person 50's export has its stamp cut to whole ms, a quarter of a sample at most)"""
    import ucl; from datetime import datetime
    st = [datetime.strptime(re.search(r"^Mk1=New Segment,,1,1,0,(\d{20})", ucl.text(glob.glob(f"{ucl.SRC}/EEG*/{i}/{d}/*.vmrk")[0]), re.M)[1], "%Y%m%d%H%M%S%f") for d in ("raw", "export")]; k = (st[1] - st[0]).total_seconds() * 250; assert abs(k - round(k)) < .26, (i, k); return round(k)
def one(i):
    import ucl
    t = time.time(); f = glob.glob(f"{ucl.SRC}/EEG*/{i}/raw/*.eeg")[0]; h = ucl.text(f[:-3] + "vhdr"); n = re.findall(r"^Ch\d+=([^,]+),,0\.5,µV$", h, re.M); assert len(n) == 64
    X = np.memmap(f, "<i2", "r").reshape(-1, 64); o = shift(i); n_out = ucl.export(i)[1].shape[1]; v = (ucl.export(i)[2] + o) * 20; assert set(np.diff(v)) == {L5} and len(v) == NV
    b = firwin(2001, 90, fs=5000); out = []; j = np.arange(NV); lo, hi = np.maximum(j - 15, 0), np.minimum(j + 16, NV); n_end = min(L5, len(X) - v[-1])
    for c in range(64):
        x = X[:, c].astype(np.float64) * .5; x -= np.median(x); E = np.stack([np.r_[x[k:k + L5], np.zeros(max(0, k + L5 - len(x)))] for k in v]); E0 = E - E.mean(1, keepdims=True); cs = np.cumsum(np.vstack([np.zeros((1, L5)), E0]), 0); T = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
        for q, k in enumerate(v): m = min(L5, len(x) - k); x[k:k + m] -= T[q, :m]
        out.append(fftconvolve(x, b, "same")[::20].astype(np.float32))
    os.makedirs(OUT, exist_ok=True); np.savez(f"{OUT}/{i}.npz", names=np.array([{"O9": "I1", "O10": "I2"}.get(c, c) for c in n]), x=np.stack(out)[:, o:o + n_out], v=v // 20 - o, shift=o); return json.dumps(dict(id=i, shift=o, n=len(out[0]), s=round(time.time() - t)))
if __name__ == "__main__":
    import multiprocessing as mp, ucl
    ids = sys.argv[2].split(",") if len(sys.argv) > 2 else ucl.IDS
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=1) as p:
        for l in p.imap_unordered(one, ids): print(l, flush=True)
    print("DONE", flush=True)
