"""The heart as a second input: one description of the ECG for every data set, on the 0.8 s grid of the EEG features.

    python heart.py nb|rest|sleep|ucl|odd|nat PROCS        writes the beats of one data set, EV/heart/{set}/{run}.npz: t (s after the first trigger), amp (size of the R wave)
NeuroBOLT: found here in its ECG channel. The other sets: the beats of our EEG cleaning (../eeg/clean768.py) or, for UCL, of ../ucl/ucl.py, read from the EEG files.

rows(r) -> 0.8 s bins x 4: heart rate (last four beat intervals), spread of the beat intervals over 12 s, size of the last R wave (it moves with breathing), spread of that size over 12 s.
A beat counts from 0.2 s after its R wave, so nothing after the end of a bin is used. Intervals below 0.4 s or above 1.8 s are left out; bins without four beats in 12 s keep the last value."""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/data/code/eeg", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../eeg")]
from cablea import *
from scipy.signal import butter, sosfiltfilt
EEGF = Path(os.environ.get("EEG2", "/data/eeg2b")); COLS = ("rate", "spread", "size", "sizespread"); DEAD = .2
def peaks_nb(run):
    """beats of one NeuroBOLT recording, from its ECG alone, with the beat finder of ../eeg/clean768.py: median beat, correlation with it, best chain of beats. (mne's detector stops at a single large spike: 2 beats in sub17.)"""
    import mne, clean768
    f = Path(os.environ.get("NBRAW", str(EV.parent / "neurobolt_data/EEG"))) / f"{run}_eeg.set"; raw = mne.io.read_raw_eeglab(f, preload=True, verbose="ERROR"); sf = float(raw.info["sfreq"]); assert sf == 250; e = raw.get_data()[raw.ch_names.index("ECG")] * 1e6
    t0 = min(o for o, d in zip(raw.annotations.onset, raw.annotations.description) if d.strip() == "R149"); p, c, _, _ = clean768.beats1(np.clip(e, *np.percentile(e, [.05, 99.95])), 0, len(e), 1., 30.); p = np.asarray(p, float); ok = (p >= 0) & (p < len(e)); p = p[ok]
    return p / sf - t0, size(e, sf, np.round(p)), float(np.mean(np.asarray(c)[np.round(p).astype(int)]))
def size(e, sf, p): b = sosfiltfilt(butter(3, [5, 20], btype="band", fs=sf, output="sos"), np.asarray(e, float)); p = np.clip(np.asarray(p, int), 0, len(b) - 1); w = int(.04 * sf); return np.array([b[max(0, i - w):i + w + 1].max() - b[max(0, i - 2 * w):i + 2 * w + 1].min() for i in p])
def file_of(r):
    n = r["run"].split(":")[-1].replace("sleep_", ""); s, k = n.split("-scan")
    if r["set"] == "ucl": return EV / f"ucl/eeg/sub-{s[3:]}_run-{int(k)}.npz"
    if r["set"] == "nat": return Path(os.environ.get("NATEEG", "/data/nat/eeg")) / f"{n}.npz"
    return EEGF / dict(rest="rest", sleep="sleep", odd="oddball")[r["set"]] / (f"{s}-scan{int(k):02d}.npz" if r["set"] == "odd" else f"sub-{s[3:]}_run-{int(k)}.npz")
def beats(r):
    """beat times in seconds after the first trigger, and the size of every R wave"""
    z = np.load(EV / f"heart/{r['set']}/{r['run'].split(':')[-1]}.npz"); return z["t"], z["amp"]
def read_beats(r):
    if r["set"] == "nb": return peaks_nb(r["run"])[:2]
    z = np.load(file_of(r), allow_pickle=True); sf = float(z["sfreq"]); trig, p = np.asarray(z["trig"], float), np.sort(np.asarray(z["rpeaks"], float)); sec = np.median(np.diff(p)) < 10; p, t0 = (p, trig[0]) if sec else (p / sf, trig[0] / sf)      # beats and triggers are in seconds in some files, in samples in others
    return p - t0, size(z["ecg"], sf, np.round(p * sf))
def rows(r):
    n = len(r["valid"]); t, amp = beats(r); rr = np.diff(t); ok = (rr > .4) & (rr < 1.8); assert ok.mean() > .5, (r["run"], "no plausible heartbeats"); t, rr, amp = t[1:][ok] + DEAD, rr[ok], np.log(np.maximum(amp[1:][ok], 1e-9)); x = np.full((n, 4), np.nan)
    for k in range(n):
        b = (k + 1) * .8; q = (t > b - 12) & (t <= b)
        if q.sum() >= 4: x[k] = 60 / rr[q][-4:].mean(), np.log(rr[q].std() + .005), amp[q][-1], np.log(amp[q].std() + .01)
    ok = np.isfinite(x[:, 0]); return x[np.maximum.accumulate(np.where(ok, np.arange(n), np.argmax(ok)))]
def causal(x, pop, n0=75):
    """distance from the mean of the scan's own past, in units of a running size that starts from the training people's (n0 bins, one minute)"""
    n = np.arange(1, len(x) + 1)[:, None]; m = np.cumsum(x, 0) / n; v = np.cumsum(x ** 2, 0) / n - m ** 2; o = (x - m) / np.sqrt((n0 * pop + n * np.maximum(v, 0)) / (n0 + n)); o[:2] = 0; return np.clip(o, -3, 3)
def maps(HR, use, tr, VR, offline=False, cols=(0, 1)):
    """lagged heart rate and spread at every volume, on the same smooth lags as the EEG (0.8 to 24 s before; offline from 12 s after)"""
    x = {i: HR[i][:, list(cols)] for i in use}; pop = np.mean([x[i].var(0) for i in tr], 0); one_ = np.ones(len(cols))
    if not offline: Bl = lag_basis(); return {i: lagged(causal(x[i], pop), one_, VR[i][1], Bl) for i in use}
    l = np.arange(-15, CFG["L"] + 1); w, Q = np.linalg.eigh(np.exp(-.5 * ((l[:, None] - l[None]) * .8 / CFG["lagsd"]) ** 2)); k = w > w.max() * 1e-3; B = Q[:, k] * np.sqrt(w[k]); out = {}
    for i in use: Z = np.clip((x[i] - x[i].mean(0)) / (x[i].std(0) + 1e-9), -3, 3); row = VR[i][1]; out[i] = np.einsum("nlk,lb->nbk", np.stack([np.where(((row - q >= 0) & (row - q < len(Z)))[:, None], Z[np.clip(row - q, 0, len(Z) - 1)], 0) for q in l], 1), B).reshape(len(row), -1)
    return out
def one(r):
    t, a = read_beats(r); (EV / f"heart/{r['set']}").mkdir(parents=True, exist_ok=True); np.savez(EV / f"heart/{r['set']}/{r['run'].split(':')[-1]}.npz", t=t, amp=a); rr = np.diff(t)
    return r["run"], len(t), "beats, rate", round(60 / float(np.median(rr)), 1), "plausible", round(float(((rr > .4) & (rr < 1.8)).mean()), 3), "change from beat to beat", round(float(np.median(np.abs(np.diff(rr)))), 3)
if __name__ == "__main__":
    import multiprocessing as mp
    runs = [{k: r[k] for k in ("run", "sub", "set")} for r in source(sys.argv[1], ["cf2"])] if sys.argv[1] != "nat" else [dict(run=f.stem, sub=f.stem.split("-scan")[0], set="nat") for f in sorted(Path(os.environ.get("NATEEG", "/data/nat/eeg")).glob("*.npz"))]
    with mp.get_context("spawn").Pool(int(sys.argv[2])) as pool:
        for x in pool.imap(one, runs): print(*x, flush=True)
