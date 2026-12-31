"""Small copies of the ECG channel and the saved beats, one file per scan: OUT/ecg/{set}/{run}.npz with e (uV), sf, t0 (first trigger, s from the start of e), beats (saved, s after the first trigger).
    python ecgs.py held|ucl|nat"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np; from pathlib import Path
which = sys.argv[1]; O = Path(os.environ.get("RC_OUT", "/data/out/heartcheck/refute")) / "ecg" / which; O.mkdir(parents=True, exist_ok=True)
if which == "nat":
    for f in sorted(Path("/data/nat/eeg").glob("nat*.npz")):
        z = np.load(f, allow_pickle=True); trig = np.asarray(z["trig"], float); p = np.sort(np.asarray(z["rpeaks"], float)); sf = float(z["sfreq"]); sec = np.median(np.diff(p)) < 10; t0 = trig[0] if sec else trig[0] / sf; np.savez(O / f"{f.stem}.npz", e=(z["ecg"].astype(np.float64) * 1e6).astype(np.float32), sf=sf, t0=t0, beats=(p if sec else p / sf) - t0, end=trig[-1] - trig[0] + 2.1)
else:
    from base import Data
    D = Data(which); h = D.h
    for i, t in D.T.items():
        r = D.runs[i]; n = r["run"].split(":")[-1]
        if which in ("held", "dev"):
            import mne
            raw = mne.io.read_raw_eeglab(h.Path(os.environ.get("NBRAW", str(h.EV.parent / "neurobolt_data/EEG"))) / f"{n}_eeg.set", preload=True, verbose="ERROR"); sf = float(raw.info["sfreq"]); e = raw.get_data()[raw.ch_names.index("ECG")] * 1e6; o = [o for o, d in zip(raw.annotations.onset, raw.annotations.description) if d.strip() == "R149"]; t0, end = min(o), max(o) - min(o) + 2.1
        else: z = np.load(h.file_of(r), allow_pickle=True); sf = float(z["sfreq"]); e = z["ecg"].astype(float) * 1e6; trig = np.asarray(z["trig"], float); t0, end = trig[0], trig[-1] - trig[0] + r["tr"]
        np.savez(O / f"{n}.npz", e=e.astype(np.float32), sf=sf, t0=t0, beats=h.beats(r)[0], end=end)
print(which, len(list(O.glob("*.npz"))), "files", round(sum(f.stat().st_size for f in O.glob("*.npz")) / 1e6), "MB")
