"""The five NeuroBOLT people have no published head movement, but four of the six scans carry four motion sensors (carbon-wire loops) in the EEG file. Course: log of the RMS of the
sensors, .5 to 12 Hz, in every volume. Moving volume: RMS above 1.5 x the scan's median. Same scores as for FD.   python cwl.py"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from base import *
import numpy as np, mne
from scipy.signal import butter, sosfiltfilt
D = Data("held"); c = D.c; score = lambda P, Y: c.corr(P, Y).mean(); M = {}
for i, t in D.T.items():
    raw = mne.io.read_raw_eeglab(f"/data/evidence/neurobolt_data/EEG/{t['run']}_eeg.set", preload=True, verbose="ERROR"); k = [j for j, n in enumerate(raw.ch_names) if n.upper().startswith("CWL")]
    if not k: print(t["run"], "no motion sensors"); continue
    sf = raw.info["sfreq"]; x = sosfiltfilt(butter(2, [.5, 12], btype="band", fs=sf, output="sos"), raw.get_data(picks=k) * 1e6, axis=1); on = np.array([o for o, d in zip(raw.annotations.onset, raw.annotations.description) if d.strip() == "R149"]); n = len(t["y"]) + c.FIRST; e = np.array([np.sqrt((x[:, int(o * sf):int((o + 2.1) * sf)] ** 2).mean()) for o in on[:n]]); M[i] = np.log(e / np.median(e)); print(t["run"], "volumes", n, "share above 1.5 x median", round(float((e > 1.5 * np.median(e)).mean()), 3))
def res(A, N): N = np.c_[np.ones(len(N)), N]; return A - N @ np.linalg.lstsq(N, A, rcond=None)[0]
g = lambda f: D.people(lambda i, t: f(i, t) if i in M else None)
full = g(lambda i, t: score(t["e1"], t["y"]) - score(t["e0"], t["y"])); print("people", D.who, "gain, all volumes", show(full))
still = lambda i: (M[i] < np.log(1.5))[c.FIRST:]
a = g(lambda i, t: score(t["e1"][still(i)], t["y"][still(i)]) - score(t["e0"][still(i)], t["y"][still(i)])); print("gain, still volumes only", show(a))
lag = lambda i: np.stack([np.r_[np.zeros(k), M[i]][c.FIRST:c.FIRST + len(D.T[i]["y"])] for k in range(8)], 1)
b0 = g(lambda i, t: score(res(t["e0"], lag(i)), res(t["y"], lag(i)))); b = g(lambda i, t: score(res(t["e1"], lag(i)), res(t["y"], lag(i)))) - b0; print("sensor course (0 to 7 volumes back) regressed out of both sides: without heart", show(b0), "gain", show(b))
(OUT / "cwl_held.json").write_text(json.dumps(dict(who=D.who, full=tint(full), still=tint(a), regressed=tint(b), people=[[float(x) for x in v] for v in (full, a, b)]))); print("CWL_DONE")
