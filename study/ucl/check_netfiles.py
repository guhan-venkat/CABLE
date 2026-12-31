"""NeuroBOLT's own loader (repository at the registered commit, its package versions) on the UCL files, against the source files.
For every person: its 16 s windows against windows cut from the EEG file by hand, its targets against Ynb of the feature cache, volume by volume.
Inputs against inputs and targets against targets; nothing joins EEG and fMRI.
    python check_netfiles.py NEUROBOLT_REPO UCL_DIR REF_NBFMT"""
import sys, warnings; warnings.filterwarnings("ignore")
repo, U, REF = sys.argv[1:4]; sys.path.insert(0, repo)
import numpy as np, mne; mne.set_log_level("ERROR")
from pathlib import Path
from scipy.signal import butter, filtfilt, resample
from dataset_maker import preproc
from dataset_maker.get_datasets import download_vu_dataset
TR = 2.16; SEVEN = ["Cuneus", "Heschl’s gyrus", "Middle frontal gyrus anterior", "Precuneus anterior", "Putamen", "Thalamus", "global signal clean"]
r0, f0, l0 = download_vu_dataset(1, 1, REF); print("reference ds003768 sub01-scan01: channels", r0.ch_names, "| columns", len(l0)); bad = 0
for p in sorted(Path(U, "nbfmt/EEG").glob("*_eeg.set")):
    s = int(p.name[3:5]); raw, f, lab = download_vu_dataset(s, 1, U + "/nbfmt"); raw.load_data(); before = raw.get_data() * 1e6; raw.filter(l_freq=0.5, h_freq=None)
    Y = f[SEVEN].to_numpy().T; b, a = butter(N=5, Wn=0.15 / (0.5 / TR), btype="low"); Yn, _ = preproc.normalize_data(filtfilt(b, a, Y, axis=1)); d, _ = preproc.epoching_seq2one(raw, Yn, -16, 0, "R149", ifnorm=0, crop=3200); n = len(d["eeg"])
    z = np.load(f"{U}/cache3/sub-{s}-run1.npz"); T = np.array([np.asarray(q).ravel() for q in d["fmri"]]); ev = mne.events_from_annotations(raw)[0][:, 0] - raw.first_samp; vol = [k for k in range(len(ev)) if ev[k] - 3200 >= 0 and ev[k] < raw.n_times]
    e = np.load(f"{U}/eeg/sub-{s}_run-1.npz"); ch = [str(c) for c in e["channels"]]; own = [c for c in ("Cz", "O1", "F7") if c in ch]; x = {c: e["eeg"][ch.index(c)][:before.shape[1] * 5 // 4].astype(float) * 1e6 for c in own}      # the part that is in the network file
    # their 200 Hz signal against the 250 Hz file resampled by hand. MNE's resampling moves every recording by up to 3 ms (it pads to a power of two): measured, then taken out
    F = np.fft.rfftfreq(before.shape[1], 1 / 200); ms, rr = [], []
    for c in own:
        q, h = before[raw.ch_names.index(c)], resample(np.pad(x[c], 500, mode="edge"), round((len(x[c]) + 1000) * .8))[400:][:before.shape[1]]; m = min(len(q), len(h)) // 40 * 40; f = np.fft.rfftfreq(m, 1 / 200); A, B = np.fft.rfft(q[:m] * np.hanning(m)), np.fft.rfft(h[:m] * np.hanning(m)); k = (f > 2) & (f < 20); G = A[k] * np.conj(B[k])
        t = -(np.abs(G) * np.angle(G) * f[k]).sum() / (np.abs(G) * f[k] ** 2).sum() / (2 * np.pi); ms.append(1000 * t); u = np.fft.irfft(np.fft.rfft(h[:m]) * np.exp(-2j * np.pi * f * t), m); rr.append(np.corrcoef(q[400:m - 400], u[400:m - 400])[0, 1])
    err, r_ = max(ms, key=abs), min(rr)
    X = raw.get_data() * 1e6; w = max(np.abs((X[:, ev[k] - 3200:ev[k]] - X[:, ev[k] - 3200:ev[k] + 1].mean(1, keepdims=True)) - d["eeg"][j]).max() for j, k in list(enumerate(vol))[:: max(1, len(vol) // 7)]) if len(vol) == n else np.nan
    y = np.abs(T - z["Ynb"][vol]).max() if len(vol) == n else np.nan; ok = raw.ch_names == r0.ch_names and lab == l0 and w < 1e-6 and y < 1e-5 and abs(err) < 5 and r_ > .995; bad += not ok
    print(p.name[:12], "windows", n, "volumes", vol[0], "to", vol[-1], "| window", np.shape(d["eeg"][0]), "| 200 Hz signal against the source: shift %.1f ms, r %.5f | largest error: window %.1e uV, target against Ynb %.1e" % (err, r_, w, y), "| EEG sd uV", round(float(np.std(d["eeg"][n // 2])), 1), "OK" if ok else "FAILED", flush=True)
print("failed", bad)
