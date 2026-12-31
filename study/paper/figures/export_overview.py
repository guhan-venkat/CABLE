"""Real data for the overview figure: the person whose accuracy is the median of the 22 (the rule of export.py), one scan, the 24 s before its middle volume.
    python export_overview.py OUT.json"""
import json, sys; sys.path[:0] = ["/data/code/model24"]
import numpy as np, mne, cablea
from scipy.signal import butter, sosfiltfilt
E, run, split = "/data/evidence/neurobolt_data/EEG/", "sub21-scan01", "loso_sub21"
R = next(r for r in cablea.runs_of("C1a", ["fa_cf2"]) if r["run"] == run); Y = R["Ynb"].astype(float); n, TR = len(Y), 2.1; v = n // 2; t0 = v * TR
raw = mne.io.read_raw_eeglab(E + run + "_eeg.set", preload=True, verbose="ERROR"); fs = raw.info["sfreq"]; on = next(a["onset"] for a in raw.annotations if a["description"] == "R149")
a, b = int((on + t0 - 24) * fs), int((on + t0) * fs); ch = ["Fz", "Cz", "Pz", "Oz"]; X = raw.get_data(picks=ch) * 1e6; X = sosfiltfilt(butter(4, [1, 45], "bandpass", fs=fs, output="sos"), X)[:, a:b:2]
ecg = raw.get_data(picks=["ECG"])[0] * 1e6; ecg = sosfiltfilt(butter(2, [1, 40], "bandpass", fs=fs, output="sos"), ecg)[a:b:2]; B = np.load(f"/data/evidence/bridge009/heart/nb/{run}.npz")["t"]; near = B[(B > t0 - 40) & (B < t0)]
F = R["fa_cf2"].astype(float).reshape(-1, 26, 22); names = [c.upper().replace("'", "") for c in raw.ch_names[:26]]; post = [names.index(c) for c in ("P3", "P4", "O1", "O2", "P7", "P8", "PZ", "POZ", "OZ")]
F[~np.isfinite(F)] = np.nan; G = np.nanmean(F[:, post], 1); G = (G - np.nanmean(G, 0)) / np.nanstd(G, 0); r1 = int(np.floor(t0 / .8)); G = G[r1 - 30:r1]
grid = (np.arange(r1 - 30, r1) + 1) * .8; hr = [60 / np.mean(np.diff(near[near + .2 <= g][-5:])) for g in grid]
P = np.load(f"/data/out/g/C1a/{split}.npz"); p = P[f"ens|{run}"].astype(float); y = Y[12:]; print("prediction", p.shape, "target", y.shape); assert len(p) == len(y); q = [np.corrcoef(p[:, j], y[:, j])[0, 1] for j in range(7)]; print("r", np.round(q, 3), round(float(np.mean(q)), 4))
zs = lambda x: (x - x.mean(0)) / x.std(0)
pe = np.load(f"/data/out/c/C1a_to/{split}.npz")[f"ens|{run}"].astype(float); assert pe.shape == y.shape; qe = [np.corrcoef(pe[:, j], y[:, j])[0, 1] for j in range(7)]; print("r from the EEG alone", np.round(qe, 3), round(float(np.mean(qe)), 4))       # as in table 3: training people only, no heart rate
json.dump(dict(run=run, volume=v, t=t0, tr=TR, channels=ch, eeg=X.round(2).tolist(), ecg=ecg.round(1).tolist(), beats=(near[near > t0 - 24] - t0).round(3).tolist(), step=2 / fs, maps=G.round(3).tolist(), heart_rate=np.round(hr, 2).tolist(), measured=zs(y).round(3).tolist(), predicted=(zs(p) * np.array(q)).round(3).tolist(), r=np.round(q, 4).tolist(), predicted_eeg=(zs(pe) * np.array(qe)).round(3).tolist(), r_eeg=np.round(qe, 4).tolist()), open(sys.argv[1], "w"))
