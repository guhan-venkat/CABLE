"""NATVIEW raw EEG (5 kHz, 64 channels, .set) -> cleaned EEG at 250 Hz.  EEG only, no fMRI value is read (only the number of volumes).
    python nat_eeg.py PROCS [regex of run names]        writes /data/nat/eeg/{run}.npz and /data/nat/eeg/log/{run}.json

The cleaning chain is the one made for ds003768 (frozen/clean768.py, an unchanged copy of the colleague's file of 12/28 20:44 PST): same amplifier, same rate, same TR
(10,500 samples), same reference (FCz), two volumes before the first trigger, gradients that start 13 ms before the trigger. Different here, set below:
  1 61 scalp channels instead of 30
  2 38 slices instead of 35, so the ECG gain is estimated per phase of a 276.3-sample slice
  3 the samples come from .set files (memory map, uV in steps of 0.5)
  4 27 of 392 runs have missing triggers. `grid` finds the first and last gradient in every run; without a full set of triggers the volumes are counted from there
  5 gradients of another scan before or after (sub-05 checker) are cut away before the cleaning, so its filters never see them
  6 a zero-phase notch of 0.6 Hz at the slice rate and its multiples (18.10, 36.19, 54.29 Hz). What is left there after the template follows the movement of the head."""
import json, os, re, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2"); warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "frozen")]
import clean768 as C, setio, raweeg, runs as N
OUT = Path(os.environ.get("NAT_EEG", "/data/nat/eeg")); NSL, TR, ON = 38, 10500, 21070      # slices, samples per volume, samples from the first gradient to the first trigger (2 volumes + 14 ms)
SCALP = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz', 'Pz', 'Oz', 'FC1', 'FC2', 'CP1', 'CP2', 'FC5', 'FC6', 'CP5', 'CP6', 'TP9', 'TP10', 'POz',
         'F1', 'F2', 'C1', 'C2', 'P1', 'P2', 'AF3', 'AF4', 'FC3', 'FC4', 'CP3', 'CP4', 'PO3', 'PO4', 'F5', 'F6', 'C5', 'C6', 'P5', 'P6', 'AF7', 'AF8', 'FT7', 'FT8', 'TP7', 'TP8', 'PO7', 'PO8', 'Fpz', 'CPz']
class Bits:
    """the .set samples lo..hi in amplifier steps of 0.5 uV, as clean768 expects them (it reads one channel at a time)"""
    def __init__(s, x, lo=0, hi=None): s.x = x[lo:hi]; s.shape = s.x.shape
    def __len__(s): return len(s.x)
    def __getitem__(s, k): return np.asarray(s.x[k], np.float64) * 2
def ungate(e, m0, k, it=3, nph=14):
    """clean768.ungate for 38 slices per volume"""
    n = len(e); x = C.hp(e); t = (np.arange(n) - m0) * float(C.Q) + C.PRE; ph = ((t % k["P"]) / (k["P"] / NSL) * nph).astype(int) % nph; ins = (t >= k["K"][0] * k["P"]) & (t < (k["K"][-1] + 1) * k["P"]); g = np.ones(nph); low = C.sos("low", 8., n=3)
    for _ in range(it): y = x.copy(); y[ins] /= g[ph[ins]]; s = C.sosfiltfilt(low, y); g = np.array([(x[ins & (ph == j)] * s[ins & (ph == j)]).sum() / (s[ins & (ph == j)] ** 2).sum() for j in range(nph)]); g /= np.sort(g)[:nph // 2].mean()
    x[ins] /= g[ph[ins]]; return x
C.SCALP = SCALP; C.ungate = ungate
def names_of(p): h = open(p + ".vhdr", encoding="utf-8", errors="replace").read(); return re.findall(r"^Ch\d+=([^,]+),,0\.5,", h, re.M)
def triggers(p): t = open(p + ".vmrk", encoding="utf-8", errors="replace").read(); return np.array([int(a) for d, a in re.findall(r"^Mk\d+=[^,]*,([^,]*),(\d+),", t, re.M) if d.strip() == "R128"], int) - 1
def noisy(x, chans=(2, 9, 17, 24, 45), w=10, gap=50):
    """stretches with gradients: first and last sample. RMS of the first difference in 2 ms pieces above a tenth of its usual size during the scan; pauses below 100 ms are part of a scan"""
    n = len(x) // w * w; o = []
    for c in chans: d = np.diff(np.asarray(x[:n, c], np.float64), prepend=float(x[0, c])); e = np.sqrt((d.reshape(-1, w) ** 2).mean(1)); o.append(e / np.quantile(e, .8))
    k = np.flatnonzero(np.median(o, 0) > .1); j = np.flatnonzero(np.diff(k) > gap); a, b = k[np.r_[0, j + 1]], k[np.r_[j, len(k) - 1]] + 1; keep = b - a > 1000; return np.stack([a[keep] * w, b[keep] * w], 1)      # at least 2 s long
def grid(x, trig, nv):
    """sample of trigger 0, the quiet limits around the scan, and how both were found"""
    G = noisy(x); full = len(trig) in (nv, nv + 1) and np.ptp(np.diff(trig)) <= 2; L = (G[:, 1] - G[:, 0]) / TR
    if full: i = int(np.argmin(np.abs(G[:, 0] - (trig[0] - ON)))); i = i if abs(G[i, 0] - (trig[0] - ON)) < TR else int(np.argmax((G[:, 0] <= trig[0]) & (G[:, 1] > trig[0])))
    else: i = int(np.argmin(np.abs(L - nv - 2)))
    p0 = int(trig[0]) if full else int(G[i, 0]) + ON; lo = int(G[i - 1, 1]) + 5000 if i else 0; hi = int(G[i + 1, 0]) - 5000 if i + 1 < len(G) else len(x)
    return p0, min(lo, p0 - 2 * TR - 200), max(hi, p0 + nv * TR + 200), dict(from_="triggers" if full else "gradients", n_trig=len(trig), on_to_first=round((G[i, 0] - p0) / TR, 4), scan_TR=round(float(L[i]), 3), other_scans=[[int(a), int(b)] for j, (a, b) in enumerate(G) if j != i])
def notch(y):
    from scipy.signal import iirnotch, filtfilt
    for m in (1, 2, 3): f = m * NSL / 2.1; y = filtfilt(*iirnotch(f, f / .6, fs=250), y, axis=-1)
    return y
def load(r, file=None):
    p = N.path(r, "eeg"); x = setio.data(file or p + ".set"); names = names_of(p); assert x.shape[1] == 64 == len(names) and set(SCALP) | {"ECG", "EOGL", "EOGU"} == set(names), names
    nv = r["dim"][3]; t = triggers(p); p0, lo, hi, g = grid(x, t, nv); lo = max(0, lo); X = Bits(x, lo, hi); nv = min(nv, (len(X) - (p0 - lo) + 60) // TR); return X, names, p0 - lo + TR * np.arange(nv), dict(g, p0=p0, lo=lo, hi=hi, n_vol_eeg=int(nv), n_vol=r["dim"][3])
def one(r):
    f = OUT / f"{r['run']}.npz"; t0 = time.time()
    if f.exists(): return json.dumps(dict(id=r["run"], skipped=True))
    file = None
    try:
        file, tmp = raweeg.get(N.path(r, "eeg").split("/data/raw/")[1] + ".set"); t1 = time.time(); X, names, pos, g = load(r, file); g["fetch_s"] = round(t1 - t0); Y, ecg, b, bad, log, _ = C.clean(X, names, pos); Y = notch(Y); (OUT / "log").mkdir(parents=True, exist_ok=True); t = f"{f}.part.npz"
        np.savez(t, eeg=(Y * 1e-6).astype(np.float32), ecg=(ecg * 1e-6).astype(np.float32), sfreq=250., channels=np.array(SCALP), trig=(pos - pos[0]) / 5000., rpeaks=b, bad=np.array(bad, dtype="U4"))
        log = dict(id=r["run"], n=Y.shape[1], **g, **log); json.dump(log, open(OUT / f"log/{r['run']}.json", "w"), default=float); os.replace(t, f); return json.dumps({**{k: v for k, v in log.items() if k not in ("loudness", "to_pred", "corr_pred")}, "s": round(time.time() - t0)}, default=float)
    except Exception as e: import traceback; return json.dumps(dict(id=r["run"], error=repr(e)[:300], tb=traceback.format_exc()[-900:]))
    finally:
        if file and tmp and os.path.exists(file): os.remove(file)
if __name__ == "__main__":
    import multiprocessing as mp
    R = [r for r in N.runs() if len(sys.argv) < 3 or re.search(sys.argv[2], r["run"])]; one_day = {"sub-01", "sub-02", "sub-03", "sub-09", "sub-18"}; R.sort(key=lambda r: (r["sub"] in one_day, ["rest", "checker", "inscapes"].index(r["task"]) if r["task"] in ("rest", "checker", "inscapes") else 9, r["sub"], r["ses"])); R = [r for r in R if "n_trig" in r]
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=2) as pool:
        for i, l in enumerate(pool.imap_unordered(one, R), 1): print(f"{i}/{len(R)}", l, flush=True)
    print("STAGE_DONE eeg", flush=True)
