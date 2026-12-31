"""Pieces shared by null.py and out_score.py: which fMRI a prediction is scored on, the stimulus course, statistics.   Rules: PROTOCOL_outside.md"""
import json, os, sys
from zlib import crc32
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import gamma, t as tdist
HERE = Path(__file__).resolve().parent; NAT, OUT0 = Path("/data/nat"), Path("/data/outside"); FIRST, NV, TR = 12, 98, 2.1; NOISE = bool(os.environ.get("NOISE")); V = np.arange(FIRST, NV)
ROIS7 = ["cuneus", "heschl’s gyrus", "middle frontal gyrus anterior", "precuneus anterior", "putamen", "thalamus", "global signal clean"]
USED = json.loads((HERE / "runs_used.json").read_text())["runs"]; CHK = sorted(n for n in USED if n.endswith("-checker")); person = lambda n: n.split("-scan")[0]; session = lambda n: int(n.split("-scan")[1].split("-")[0]); kind = lambda n: n.split("-")[2].split(".")[0]; version = lambda n: n.split(".")[1] if "." in n else ""
def zs(x): return (x - x.mean(0)) / (x.std(0) + 1e-9)
def corr(a, b): return (zs(a) * zs(b)).mean(0)
def truth_of(rec):
    """fMRI runs that a recording is scored on: the person's usable checkerboard runs of other days; without one, the only usable run, and then never for EEG recorded during that run"""
    p, s, k = person(rec), session(rec), kind(rec); mine = [n for n in CHK if person(n) == p]
    if k == "on" and f"{p}-scan{s}-checker" not in mine: return []                                         # inside EEG of a run that the motion rule takes out
    other = [n for n in mine if session(n) != s]; return other if other else ([] if k == "on" else mine)
def lowpass(roi):
    """the target filter of retarget.py on any number of regions (scale does not matter for r)"""
    b, a = butter(N=5, Wn=.15 / (.5 / TR), btype="low"); T = filtfilt(b, a, roi.T.astype(float), axis=1); return (T - T.mean(1, keepdims=True)).T
def fmri(run, k=0):
    """volumes 12 on x (64 regions, global signal, global signal clean), and the column names; what the model is trained on"""
    z = np.load(NAT / f"fmri/{run}.npz"); names = [str(c) for c in z["roi_names"]]; Y = z["roi"]
    n = len(np.load(NAT / f"cache3/{run}.npz")["Ynb"]); Y = Y[:n]
    if NOISE: from scipy.ndimage import gaussian_filter1d; Y = gaussian_filter1d(np.random.default_rng(crc32(run.encode())).normal(size=Y.shape), 2., axis=0)
    return zs(lowpass(Y)[FIRST:]), names
def truth(run): y, names = fmri(run); return zs(y[:NV - FIRST]), names                                     # volumes 12 to 97 (one run has 102 volumes, all others 98)
def seven(names): low = [n.lower().replace("'", "’") for n in names]; return [low.index(r) for r in ROIS7]
def hrf(dt): t = np.arange(0, 32, dt); h = gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6; return h / h.sum()       # the usual two-gamma response
OFFSET = lambda p: json.loads((OUT0 / "offsets.json").read_text())[p] / 5000                               # s from the first volume to the marker S 1
def stim(p):
    """flicker on (20 to 40 s of every 40 s cycle after S 1) convolved with the usual response, at volumes 12 on; mean 0, SD 1"""
    dt = .1; t = np.arange(0, NV * TR, dt); c = t - OFFSET(p); box = ((c >= 0) & (c < 200) & (c % 40 >= 20)).astype(float); y = np.convolve(box, hrf(dt))[:len(t)]; return zs(np.interp(V * TR, t, y))
def cycle(x, p, grid=np.arange(0, 40, 1.)):
    """mean course over cycles 2 to 5 at 0 to 39 s after the start of the cycle (rest first, flicker from 20 s); x: volumes 12 on"""
    t = V * TR - OFFSET(p); return np.mean([np.interp(c * 40 + grid, t, x) for c in range(1, 5)], 0)
def flips(d):
    """two-sided sign flip over people, all 2^n patterns up to 20 people, otherwise 1,000,000 random ones"""
    d = np.asarray(d, float); n = len(d); m = abs(d.mean()) - 1e-12
    if n <= 20: S = ((np.arange(2 ** (n - 1))[:, None] >> np.arange(n)) & 1).astype(np.int8) * 2 - 1; return float((np.abs(S @ d) / n >= m).mean())
    r = np.random.default_rng(0); k = sum(int((np.abs((r.integers(0, 2, (100000, n), dtype=np.int8) * 2 - 1) @ d) / n >= m).sum()) for _ in range(10)); return (1 + k) / (1 + 10 ** 6)
def group(d):
    d = np.asarray([x for x in d if np.isfinite(x)], float); n = len(d)
    if n < 3: return dict(mean=float(d.mean()) if n else None, n=n)
    h = tdist.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n); return dict(mean=round(float(d.mean()), 4), lo=round(float(d.mean() - h), 4), hi=round(float(d.mean() + h), 4), p=round(flips(d), 5), n=n, above=int((d > 0).sum()))
def by_person(S):
    """{(recording, fMRI run): value} -> {person: mean over pairs}"""
    o = {}
    for (rec, run), v in S.items(): o.setdefault(person(rec), []).append(v)
    return {p: np.mean(v, 0) for p, v in sorted(o.items())}
