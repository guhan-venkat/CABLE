"""first look: what the EEG below 1 Hz holds in the NeuroBOLT development people. python slow1.py OUT PROCS
band-passed forward only; every 0.8 s bin uses samples up to its end"""
import os, sys, json; sys.path[:0] = ["/data/code/model19"]
from cablea import *
from scipy.signal import butter, sosfilt, sosfreqz
import mne
def one(run):
    f = f"/data/evidence/neurobolt_data/EEG/{run}_eeg.set"; raw = mne.io.read_raw_eeglab(f, preload=True, verbose="ERROR"); sf = 250; X = raw.get_data() * 1e6; ch = raw.ch_names; t0 = min(o for o, d in zip(raw.annotations.onset, raw.annotations.description) if d.strip() == "R149")
    eeg = [i for i, c in enumerate(ch) if not c.startswith(("EOG", "EMG", "ECG", "CWL"))][:26]; out = {}
    x = X[eeg].reshape(len(eeg), -1); d = 25; k = x.shape[1] // d * d; x = x[:, :k].reshape(len(eeg), -1, d).mean(2)                  # 10 Hz after block averages (backward looking: each value ends with its block)
    fs = 10.; x = x - x[:, :1]; ref = x - x.mean(0); e = np.array([X[i][:k].reshape(-1, d).mean(1) for i, c in enumerate(ch) if c.startswith("EOG")]); e = e - e[:, :1]
    bp = lambda z, a, b: sosfilt(butter(3, [a, b], btype="band", fs=fs, output="sos"), z, axis=1)
    return run, dict(t0=t0, breath=bp(ref, .15, .45).astype(np.float32), common=bp(x.mean(0, keepdims=True), .15, .45).astype(np.float32), slow=bp(ref, .01, .15).astype(np.float32), mid=bp(ref, .45, 1.2).astype(np.float32), eog=bp(e, .15, 4.).astype(np.float32), ch=[ch[i] for i in eeg])
if __name__ == "__main__":
    import multiprocessing as mp
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); runs = [r["run"] for r in runs_of("C1a", ["cf2"])]
    with mp.get_context("spawn").Pool(int(sys.argv[2])) as p:
        for n, z in p.imap_unordered(one, runs): np.savez(out / f"{n}.npz", **z); print(n, z["breath"].shape, z["ch"][:3], round(z["t0"], 1), "SD breath", z["breath"].std().round(2), "slow", z["slow"].std().round(2), flush=True)
    print("SLOW1_DONE")
