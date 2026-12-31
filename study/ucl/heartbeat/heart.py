"""UCL set, EEG only. What the heartbeat step does to EEG that holds no heartbeat artefact, at every person's own heartbeat marks.
Steps    AAS  the authors' step as recovered from the data: average of 21 beats (10 before, this one, 10 after) at their marks, subtracted from
              midway between two marks to midway between the next two, shifted by the person's delay
         OBS  the step of the ds003768 pipeline: mean + 3 principal components of all beats, window -0.3 to +0.7 of the median interval
EEG      known    1/f noise + 10 Hz + 5.5 Hz rhythms with known, independent amplitude courses (the generator used to test the ds003768 cleaning)
         twin     the person's own cleaned EEG with its phases replaced by random ones, the same for all channels: same spectrum, same relation
                  between channels, nothing locked to the heart
         real     the signal before the heartbeat step (raw file, scanner noise removed): the output is compared with the authors' export
    python heart.py PROCS [IDS]    -> UCL_HEART/heart.jsonl; summary.py prints the table"""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "2")
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
from scipy.signal import butter, sosfiltfilt
FS, N = 250, 162000; BANDS = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30))
DELAY = {"32": -.164, "35": -.248, "36": -.368, "37": -.216, "38": -.044, "39": -.204, "40": -.22, "42": -.192, "43": -.184, "44": -.288, "45": -.088, "46": -.156, "47": -.328, "48": -.256, "49": -.108, "50": -.084}   # start of a median-length segment after its mark, s (segment.py)

def segments(r, d, T):
    """first and last+1 sample of every beat's segment"""
    m = np.median(np.diff(r)); mid = (r[1:] + r[:-1]) / 2; s = np.round(np.r_[r[0] - m / 2, mid] + d + m / 2).astype(int); e = np.r_[s[1:], round(r[-1] + m / 2 + d + m / 2)]; return s, e
def aas(x, r, d, J=10):
    s, e = segments(r, d, x.shape[1]); y = x.copy(); n = len(r); pad = 2000; P = np.pad(x, ((0, 0), (pad, pad)))
    for k in range(n):
        a, b = max(s[k], 0), min(e[k], x.shape[1])
        if b <= a: continue
        q = r[max(0, k - J):min(n, k + J + 1)] - r[k]; y[:, a:b] -= np.mean([P[:, a + j + pad:b + j + pad] for j in q], 0)
    return y, s[(s > 0) & (s < x.shape[1])]
def obs(x, r):
    import b9ext as s
    rr = int(np.median(np.diff(r))); pre, post = int(.3 * rr), int(.7 * rr); keep = [q for q in r if q >= pre and q + post <= x.shape[1]]; y = x.copy()
    for c in range(len(x)):
        A = s._obs_subtract(np.stack([x[c, q - pre:q + post] for q in keep]), 3)
        for q, e in zip(keep, A): y[c, q - pre:q + post] = e
    k = np.array(keep); return y, np.r_[k - pre, k + post]

def twin(x, g):
    F = np.fft.rfft(x - x.mean(1, keepdims=True), axis=1); p = np.exp(2j * np.pi * g.random(F.shape[1])); p[0] = 1; return np.fft.irfft(F * p, x.shape[1], axis=1)
def known(T, names, g):
    t = np.arange(T) / FS; bp = lambda x, lo, hi: sosfiltfilt(butter(3, [lo, hi], btype="band", fs=FS, output="sos"), x)
    def slow(sd): x = bp(g.normal(size=T), .005, .12); return x / x.std() * sd
    def pink(): f = np.fft.rfftfreq(T, 1 / FS); a = np.zeros(len(f)); m = (f >= 1) & (f <= 60); a[m] = 1 / f[m]; x = np.fft.irfft(a * np.exp(2j * np.pi * g.random(len(f))), T); return x / x.std()
    ea, et = np.clip(1 + slow(.8), 0, None), np.clip(1 + slow(.8), 0, None); ph = lambda f0: 2 * np.pi * f0 * t + np.cumsum(g.normal(size=T)) * .06; A, H = ea * np.cos(ph(10.)), et * np.cos(ph(5.5)); w = {"O1": 1, "O2": 1, "Oz": 1, "POz": .9, "P7": .8, "P8": .8, "P3": .7, "P4": .7, "Pz": .7}; c = pink()
    return np.stack([9 * (.5 * c + .85 * pink()) + 22 * w.get(n, .3) * A * .7 + 9 * H * .7 for n in names])

bp = lambda x, lo, hi: sosfiltfilt(butter(4, [lo, hi], btype="band", fs=FS, output="sos"), x, axis=-1)
def course(v): return np.log(np.lib.stride_tricks.sliding_window_view(v ** 2, 500, axis=-1)[:, ::200].mean(-1))
cc = lambda A, B: np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(A, B)]); med = lambda a: round(float(np.median(a)), 3)
def judge(x, y, q=slice(2160, -2160)):
    """share of power kept, error power / true power, correlation of the signal and of the 2 s log-power course; median channel, and lowest channel for the course"""
    o = {}
    for b, (lo, hi) in BANDS.items(): u, v = bp(x, lo, hi)[:, q], bp(y, lo, hi)[:, q]; P = lambda w: (w ** 2).mean(1); c = cc(course(u), course(v)); o[b] = [med(P(v) / P(u)), med(P(v - u) / P(u)), med(cc(u, v)), med(c), round(float(c.min()), 3)]
    return o
def feature(x, y, names):
    """the model's own spectral feature (cf2: causal, 2 s Hann windows every 0.8 s): r between true and cleaned EEG, theta 3-7 Hz over 26 channels and alpha 9-13 Hz over 9 posterior ones; also the alertness index"""
    from scipy.signal import sosfilt
    def cf(x):
        z = sosfilt(butter(4, [1, 45], btype="band", fs=FS, output="sos"), x, axis=1); h = np.hanning(500); e = np.round((np.arange(810) + 1) * .8 * FS).astype(int); e = e[(e >= 500) & (e <= x.shape[1])]; P = np.abs(np.fft.rfft(np.stack([z[:, k - 500:k] for k in e], 1) * h, axis=-1)) ** 2; f = np.fft.rfftfreq(500, 1 / FS)
        return np.log(np.stack([P[..., (f >= lo) & (f < lo + 2)].mean(-1) for lo in range(1, 45, 2)], -1))
    a, b = cf(x), cf(y); post = [names.index(c) for c in ("P3", "P4", "O1", "O2", "P7", "P8", "Pz", "POz", "Oz")]; th = lambda F: F[:, :, 1:3].mean(-1); al = lambda F: F[post][:, :, 4:6].mean(-1); al_ = lambda F: al(F).mean(0) - F[post][:, :, 1:3].mean((0, 2))
    return dict(theta=med(cc(th(a), th(b))), alpha=med(cc(al(a), al(b))), alertness=round(float(np.corrcoef(al_(a), al_(b))[0, 1]), 3), all_bins=med([np.corrcoef(a[c, :, k], b[c, :, k])[0, 1] for c in range(len(a)) for k in range(22)]))
def steps(x, y, at):
    """jump put in at the window edges: change of (output - input) across the edge against its change at all other samples, uV; and against the EEG's own sample-to-sample change"""
    d = np.abs(np.diff(y - x, axis=1)); at = np.unique(at); at = at[(at > 5) & (at < x.shape[1] - 5)]; own = np.abs(np.diff(y, axis=1)); o = np.ones(d.shape[1], bool); o[at - 1] = False
    return dict(edges=len(at), jump_median=med(d[:, at - 1]), jump_95=round(float(np.percentile(d[:, at - 1], 95)), 2), elsewhere=med(d[:, o]), own_change=med(own[:, o]))
def ends(x, y): r = lambda a: np.sqrt((a ** 2).mean()); e = y - x; return [round(float(r(e[:, k * 540:(k + 1) * 540]) / r(e[:, 2160:-2160])), 2) for k in (0, 1, 298, 299)]

def one(i):
    import ucl, b9ext as s; from before import DIR
    t0 = time.time(); g = np.random.default_rng(int(i)); n, X, v, r = ucl.export(i); a = v[0]; T = X.shape[1]; d = round(DELAY[i] * FS); out = dict(id=i, beats=len(r), beats_before_scan=int((r < a).sum()), beats_after_scan=int((r >= a + N).sum()), interval_s=[round(float(q) / FS, 2) for q in np.percentile(np.diff(r), [0, 50, 100])])
    b = min(a + N, T); e = np.load(ucl.OUT / f"eeg/sub-{i}_run-1.npz"); x26 = s.vu26(e["eeg"].astype(float) * 1e6, [str(c) for c in e["channels"]], 250.); rin = r[(r >= a) & (r < b)] - a; names = list(ucl.VU26); L = x26.shape[1]
    # the marks of the scan alone, so that the signal and its marks begin and end together
    for nm, x in (("known", known(L, names, g)), ("twin", twin(x26, g))):
        y1, s1 = aas(x, rin, d); y2, s2 = obs(x, rin); out[nm] = {k: dict(judge(x, y), feature=feature(x, y, names), steps=steps(x, y, q), ends=ends(x, y)) for k, y, q in (("AAS", y1, s1), ("OBS", y2, s2))}
    z = np.load(f"{DIR}/before/{i}.npz")["x"].astype(float); lk = ucl.used(i); B, E = z[lk][:, :T], X[lk]; f = butter(4, [.5, 35], btype="band", fs=FS, output="sos"); B, E = (sosfiltfilt(f, q, axis=1) for q in (B, E))
    y1, s1 = aas(B, r, d); y2, _ = obs(B, r); c = slice(a, b); out["real"] = {k: judge(E[:, c], y[:, c]) for k, y in (("no step", B), ("AAS", y1), ("OBS", y2))}; sh = s1[(s1 > a) & (s1 < b)] - a; out["real"]["steps AAS"] = steps(B[:, c], y1[:, c], sh)
    out["s"] = round(time.time() - t0); return json.dumps(out)
if __name__ == "__main__":
    import multiprocessing as mp, ucl; from before import DIR
    ids = sys.argv[2].split(",") if len(sys.argv) > 2 else ucl.IDS
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=1) as p, open(DIR + "/heart.jsonl", "a") as fh:
        for l in p.imap_unordered(one, ids): print(l, flush=True); fh.write(l + "\n"); fh.flush()
    print("DONE", flush=True)
