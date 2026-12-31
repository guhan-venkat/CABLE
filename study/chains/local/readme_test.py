"""the examples of the public README, run in a folder that holds only cable.py, gaps.py and weights/"""
import sys, numpy as np
sys.path.insert(0, ".")
import cable, gaps
z = np.load("/data/evidence/ucl/eeg26/sub35-scan01.npz"); eeg, fs = z["eeg"], float(z["sfreq"]); tr = 2.16; q = np.load("/data/evidence/ucl/cache3/sub-35-run1.npz"); Y = q["Ynb"].astype(float); n_volumes = len(Y); beats = np.load("/sleep/evidence4/bridge009/heart/ucl/sub35-scan01.npz")["t"]
corr = lambda a, b: float(np.mean([np.corrcoef(a[:, s], b[:, s])[0, 1] for s in range(7)]))
print("eeg", eeg.shape, fs, "volumes", n_volumes, "beats", len(beats))
model = cable.load("weights/cable_eeg.npz"); print(model["signals"]); y = cable.predict(model, eeg, fs, tr, n_volumes); print("predict", y.shape, "r", round(corr(y[12:], Y[12:]), 4))
live = cable.Live(model, fs); out = []; step = int(round(tr * fs))
for v in range(60):
    t = v * tr; a, b = int(round((v - 1) * tr * fs)), int(round(v * tr * fs))
    if v: live.push(eeg[:, a:b])
    out.append(live.volume(t))
out = np.array(out); print("live", out.shape, "largest difference from predict, volumes 12 to 59:", float(np.abs(out[12:] - y[12:60]).max()))
mh = cable.load("weights/cable_eeg_heart.npz"); yh = cable.predict(mh, eeg, fs, tr, n_volumes, beats); print("with the heart r", round(corr(yh[12:], Y[12:]), 4))
raw = q["Yraw"].astype(float) if "Yraw" in q.files else Y; f = raw.copy(); hide = np.zeros(n_volumes, bool); hide[100:120] = hide[200:220] = True; f[hide] = np.nan
filled, sd = gaps.fill(cable.load("weights/cable_gaps.npz"), eeg, fs, tr, f, beats); print("filled", filled.shape, sd.shape, "missing left:", int(np.isnan(filled).sum()), "measured volumes unchanged:", bool(np.allclose(filled[~hide], raw[~hide])), "r in the gaps", round(corr(filled[hide], raw[hide]), 3), "inside 95%:", round(float((np.abs(filled - raw)[hide] < 1.96 * sd[hide]).mean()), 3))
