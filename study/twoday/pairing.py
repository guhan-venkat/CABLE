"""Do the EEG file and the fMRI file of a run belong together, and is their clock the same? Head movements show in both.   python pairing.py OUT.json      (written after the lock; an audit, it changes nothing)
EEG: log RMS of the cleaned EEG (61 channels, 1-40 Hz content as saved) in the 2.1 s of every volume. fMRI: log framewise displacement of the volume (movement between volume k-1 and k).
The displacement of volume k happens between the middles of volumes k-1 and k, so with one clock shifts -1 and 0 are the highest and about equal. Both without a slow trend (parabola). r at shifts of -4 to 4 volumes; the same with the displacement of other runs (same length, other people)."""
import json, sys
import numpy as np, runs as N
from pathlib import Path
U = json.loads((Path(__file__).resolve().parent / "runs_used.json").read_text())["runs"]; E, F = {}, {}
det = lambda y: (lambda k: y - np.polyval(np.polyfit(k, y, 2), k))(np.arange(len(y)))
for n in U:
    x = np.load(f"/data/nat/eeg/{n}.npz")["eeg"]; fd = np.load(f"/data/nat/fmri/{n}.npz")["fd"]; V = min(len(fd), x.shape[1] // 525); x = x[:, :V * 525] - x[:, :V * 525].mean(0)
    E[n] = det(np.log(np.sqrt((np.diff(x, axis=1, prepend=x[:, :1]) ** 2).reshape(61, V, 525).mean((0, 2))) + 1e-9))[1:]; F[n] = det(np.log(fd[:V] + .02))[1:]
def r(a, b, s): L = min(len(a), len(b)); a, b = a[:L], b[:L]; a, b = (a[s:], b[:L - s]) if s >= 0 else (a[:L + s], b[-s:]); return float(np.corrcoef(a, b)[0, 1])      # shift s: EEG s volumes later than the displacement
S = range(-4, 5); own = {n: [r(E[n], F[n], s) for s in S] for n in U}; other = {n: float(np.mean([r(E[n], F[m], 0) for m in U if N.person(m) != N.person(n) and N.stim(m) == N.stim(n)][:20])) for n in U}
M = np.array([own[n] for n in U]); best = [S[int(np.argmax(v))] for v in M]; print(len(U), "runs. median r by shift (volumes)", dict(zip(S, np.round(np.median(M, 0), 3).tolist()))); print("with the displacement of other people", round(float(np.median(list(other.values()))), 3)); print("runs whose best shift is -1 or 0:", sum(b in (-1, 0) for b in best)); low = sorted(U, key=lambda n: max(own[n][3], own[n][4]))[:12]; print("lowest", [(n, round(own[n][3], 2), round(own[n][4], 2)) for n in low]); print("nat15-scan1", {N.task(n): [round(own[n][3], 2), round(own[n][4], 2)] for n in U if n.startswith("nat15-scan1")})
json.dump(dict(runs=len(U), shifts=list(S), median_r=np.round(np.median(M, 0), 4).tolist(), other_people=float(np.median(list(other.values()))), each={n: np.round(own[n], 3).tolist() for n in U}), open(sys.argv[1], "w"))
