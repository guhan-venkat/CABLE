"""The same checkerboard (12 Hz flicker) with the scanner running and with the scanner off, same person, same day, same place. EEG only.   python scanner_off.py OUT.json sub-04 sub-05 ...
ON: our cleaned run. OFF: raw file, 85 Hz low-pass, 250 Hz, the same heartbeat step, no gradient step. Average reference.
 ssvep  power at the flicker rate (12 and 24 Hz, 0.1 Hz bins) over the power 0.5 to 2 Hz next to it, best of O1 O2 Oz POz PO3 PO4;  bands: power ON / OFF, median over 61 channels;  topo: correlation over channels of log band power ON and OFF"""
import json, os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np
import nat_eeg as E, setio, runs as N; from scipy.signal import welch
C = E.C; OCC = ["O1", "O2", "Oz", "POz", "PO3", "PO4"]; BANDS = [(1, 4), (4, 8), (8, 11.5), (13, 23), (25, 35), (37, 45)]; out = []
def spec(Y): Y = Y - Y.mean(0); return welch(Y, fs=250, nperseg=2500, noverlap=1250, average="median")      # median over windows, so single movements do not decide
for sub in sys.argv[2:]:
    for ses in (1, 2):
        p = f"/data/raw/raw_data/{sub}/ses-0{ses}/eeg/{sub}_ses-0{ses}_task-checkeroff_eeg"; on = f"/data/nat/eeg/nat{sub[4:]}-scan{ses}-checker.npz"
        if not (os.path.exists(p + ".set") and os.path.exists(on)): continue
        x = setio.data(p + ".set"); nm = E.names_of(p); Y = np.array([C.oaconvolve(np.pad(v - v.mean(), 600, mode="edge"), C.LP, mode="valid")[::20] for v in (np.asarray(x[:, c], float) for c in range(64))]); S = C.hp(Y[[nm.index(c) for c in E.SCALP]]); a, b = 500, S.shape[1] - 500
        r, info = C.heartbeats(Y[nm.index("ECG")], S, a, b); h, q = C.heart(S, r, a, b); S = (S - h)[:, a:b]; T = np.load(on)["eeg"][:, 25 * 250:].astype(float) * 1e6; f, P0 = spec(S); f, P1 = spec(T); o = [E.SCALP.index(c) for c in OCC]
        ss = lambda P, f0: round(float(max(P[i, np.abs(f - f0) < .06].max() / P[i, (np.abs(f - f0) > .5) & (np.abs(f - f0) < 2)].mean() for i in o)), 1); bp = lambda P, lo, hi: P[:, (f >= lo) & (f < hi)].mean(1)
        out.append(dict(run=f"nat{sub[4:]} day {ses}", beats_off=info["n_beats"], ssvep12=[ss(P1, 12), ss(P0, 12)], ssvep24=[ss(P1, 24), ss(P0, 24)], on_over_off={f"{lo}-{hi}": round(float(np.median(bp(P1, lo, hi) / bp(P0, lo, hi))), 2) for lo, hi in BANDS}, topo={f"{lo}-{hi}": round(float(np.corrcoef(np.log(bp(P1, lo, hi)), np.log(bp(P0, lo, hi)))[0, 1]), 2) for lo, hi in BANDS})); print(out[-1], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=0)
