"""Does the live code give the predictions of the training code?   python test_live.py WEIGHTS.npz PREDICTIONS.npz KEY EEG_DIR TR [HEART_DIR]
PREDICTIONS: output of cablea.py for people who are not in the weights; KEY: ens or nostate. EEG_DIR: the recordings as EEGLAB files (NeuroBOLT release). Prints agreement, and the time for one row of EEG on one core."""
import sys, time, os
import numpy as np, mne
import cable
def recording(f):
    raw = mne.io.read_raw_eeglab(f, preload=True, verbose="ERROR"); names = [c.replace("'", "").replace("FPz", "Fpz") for c in raw.ch_names]; return raw.get_data(picks=[names.index(c) for c in cable.CHANNELS]) * 1e6, float(raw.info["sfreq"])
model = cable.load(sys.argv[1]); P = np.load(sys.argv[2]); key, folder, tr = sys.argv[3], sys.argv[4], float(sys.argv[5]); hearts = sys.argv[6] if len(sys.argv) > 6 else None; worst = []
for k in [k for k in P.files if k.startswith(key + "|")]:
    n = k.split("|")[1]; x, fs = recording(f"{folder}/{n}_eeg.set"); want = P[k]; beats = np.load(f"{hearts}/{n}.npz")["t"] if hearts else (); t = time.time(); y = cable.predict(model, x, fs, tr, 12 + len(want), beats)[12:]; t = time.time() - t
    r = [np.corrcoef(a, b)[0, 1] for a, b in zip(y.T, want.T)]; worst.append(min(r)); print(f"{n}: {fs:.0f} Hz, {x.shape[1] / fs / 60:.1f} min, lowest agreement of a signal r {min(r):.6f}, largest difference {np.abs(y - want).max():.5f} (SD of the prediction {want.std():.3f}); {1000 * t / (len(want) + 12) * .8 / tr:.1f} ms for a row of 800 ms", flush=True)
print("lowest", min(worst))
