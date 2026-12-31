"""UCL set, EEG only, the files the features were made from.
1  steps at the segment edges: mean |sample-to-sample change| of the authors' export around the edges found by segment.py, against 60-160 ms away;
   the same for the rebuilt average-subtraction (hard edges) and for edges moved by a random time (nothing there)
2  first and last seconds: RMS and largest value in the first and last volume and second volume against the middle; samples over 500 uV"""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np, ucl; from before import DIR; from heart import segments, DELAY, FS, aas
from scipy.signal import butter, sosfiltfilt
rows, R = [], []; g = np.random.default_rng(0)
for i in ucl.IDS:
    n, X, v, r = ucl.export(i); a = v[0]; T = X.shape[1]; b = min(a + 162000, T); lk = ucl.used(i); s, _ = segments(r, round(DELAY[i] * FS), T); s = s[(s > a + 300) & (s < b - 300)]
    z = np.load(f"{DIR}/before/{i}.npz")["x"].astype(float)[lk][:, :T]; f = butter(4, 40, btype="low", fs=FS, output="sos"); A = sosfiltfilt(f, X[lk], axis=1); H = aas(sosfiltfilt(f, z, axis=1), r, round(DELAY[i] * FS))[0]
    def prof(x, at): d = np.abs(np.diff(x, axis=1)); d = d / np.median(d, axis=1, keepdims=True); d = d.mean(0); w = np.arange(-40, 40); P = np.mean([d[k + w] for k in at], 0); base = np.median(P[np.abs(w) >= 15]); q = np.abs(w) <= 6; return round(float(P[q].max() / base), 3), int(w[q][P[q].argmax()]) * 4, round(float(np.std(P[np.abs(w) >= 15]) / base), 3)
    R.append([i, prof(A, s), prof(H, s), prof(A, s + g.integers(60, 120, len(s)) * g.choice([-1, 1], len(s)))])
    e = np.load(ucl.OUT / f"eeg/sub-{i}_run-1.npz"); x = e["eeg"].astype(float) * 1e6; rms = lambda q: np.sqrt((q ** 2).mean(1)); y = sosfiltfilt(butter(4, [1, 45], btype="band", fs=FS, output="sos"), x, axis=1); m = rms(x[:, 1080:-1080]); my = rms(y[:, 1080:-1080]); big = np.abs(x).max(0) > 500
    rows.append([i, *(np.median(rms(x[:, q]) / m) for q in (slice(0, 540), slice(540, 1080), slice(-1080, -540), slice(-540, None))), *(np.median(rms(y[:, q]) / my) for q in (slice(0, 540), slice(-540, None))), np.abs(x[:, :540]).max(), np.abs(x[:, -540:]).max(), np.abs(x).max(), big[:540].mean(), big[-540:].mean(), big.mean()])
print("person | export: largest change near an edge against its surroundings, where (ms), spread of the surroundings | rebuilt step with hard edges | edges moved at random"); [print(*q) for q in R]; print("median over people", [round(float(np.median([q[k][0] for q in R])), 3) for k in (1, 2, 3)])
print("\nperson first/mid second/mid last-but-one/mid last/mid | 1-45 Hz: first/mid last/mid | largest uV first, last, any | share of samples over 500 uV first, last, all"); [print(q[0], *(f"{u:.2f}" for u in q[1:7]), "|", *(f"{u:.0f}" for u in q[7:10]), "|", *(f"{u:.4f}" for u in q[10:])) for q in rows]; print("median", np.median([q[1:7] for q in rows], 0).round(2).tolist(), "max", np.max([q[1:7] for q in rows], 0).round(2).tolist())
