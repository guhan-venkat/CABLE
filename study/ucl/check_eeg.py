"""UCL set, EEG only: four faults that were found in the other sets, looked for here.
1 electrode names   Every channel is compared with the signal that spherical splines predict at each place from the other channels. With the right name the best
                    place is its own or a neighbour's; two swapped names point at each other. Can the test see it? Four pairs per person are swapped on purpose.
2 heart channel     The channel called ECG around the authors' R marks: the same wave in every beat, at the rate of a heart? (The marks sit on the R peak in some
                    people and on the large blood-flow wave after it in others; for average subtraction only the same point in every beat matters.)
3 scanner lines     Power at the slice rate (30 slices in 2.16 s = 13.89 Hz) and its multiples, over the power beside each line (1 = no line).
4 loud stretches    The aligned features (ea_, fa_ of b9feat2.py) are whitened by a running mean over all 8 s segments so far, loud ones at full power. In the old
                    ds003768 files the first segment is 97 times a median one and makes up .90 of the mean after 80 s (../audit/features.md). Equal shares: .10.
    python check_eeg.py PROCS"""
import json, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np


def places_r(C, u, c):
    """r of channel c with the signal predicted at every place, from all channels but c and the one that sits there"""
    from mne.channels.interpolation import _make_interpolation_matrix as spline
    n = len(u); out = np.zeros(n)
    for p in range(n): k = [j for j in range(n) if j not in (c, p)]; w = spline(u[k], u[[p]])[0]; out[p] = w @ C[k, c] / np.sqrt(w @ C[np.ix_(k, k)] @ w * C[c, c])
    return out


def loud(x):
    """26 channels in uV, cut like b9feat2.euclidean_align: first segment over the median one, its share of the mean after 80 s, share of the last mean from segments with a sample over 500 uV"""
    from scipy.signal import butter, sosfilt
    b = sosfilt(butter(4, [1, 45], btype="band", fs=250., output="sos"), x - x.mean(0), axis=1); S = [slice(k, k + 2000) for k in range(0, x.shape[1] - 1999, 2000)]; p = np.array([np.trace(np.cov(b[:, k])) for k in S]); q = np.array([(np.abs(x[:, k]) > 500).any() for k in S])
    return [round(float(v), 3) for v in (p[0] / np.median(p), p[0] / p[:10].sum(), p[q].sum() / p.sum())]


def one(i):
    import ucl; from scipy.signal import welch
    names, X, own, q, use, (ecg, trig, beats) = ucl.scan(i); nm = [c for c, k in zip(names, use) if k]; n = len(nm); C = np.cov(ucl.band(X[use])); m, u = ucl.places(nm); D = np.linalg.norm(m[:, None] - m[None], axis=2) * 1000; near = np.sort(D + np.eye(n) * 1e9, 1)[:, 0]; g = np.random.default_rng(int(i))
    R = np.array([places_r(C, u, c) for c in range(n)]); best = R.argmax(1); d = D[np.arange(n), best]; planted = found = 0
    for _ in range(4):
        a = int(g.integers(n)); b = int(g.choice(np.flatnonzero((D[a] > 1.6 * near[a]) & (D[a] < 100)))); o = np.arange(n); o[[a, b]] = b, a; S = C[np.ix_(o, o)]; planted += 1; found += places_r(S, u, a).argmax() == b and places_r(S, u, b).argmax() == a
    far = [(nm[c], nm[best[c]], round(float(d[c])), round(float(R[c, c]), 2), round(float(R[c, best[c]]), 2)) for c in range(n) if d[c] > 1.6 * near[c]]
    out = dict(id=i, names=dict(channels=n, own=int((d == 0).sum()), neighbour=int(((d > 0) & (d <= 1.6 * near)).sum()), far=far, swapped=[(nm[c], nm[best[c]]) for c in range(n) if best[c] > c and best[best[c]] == c and d[c] > 1.6 * near[c]], planted=planted, found=int(found)))
    k = np.round(beats * 250).astype(int); k = k[(k > 100) & (k < len(ecg) - 150)]; E = np.stack([ecg[j - 50:j + 100] for j in k]); E = E - np.median(E, 1, keepdims=True); A = np.median(E, 0); r1 = np.array([np.corrcoef(v, A)[0, 1] for v in E])
    out["ecg"] = dict(beats=len(k), per_minute=round(60 / float(np.median(np.diff(beats))), 1), wave_uv=round(float(np.ptp(A))), r_single_beat=round(float(np.median(r1)), 3), unlike=int((r1 < .5).sum()))
    fr, P = welch(X[use], 250, nperseg=4320, noverlap=2160); L = {}
    for j in range(1, 7): z = np.abs(fr - j * 30 / 2.16); v = P[:, z < .04].max(1) / np.median(P[:, (z > .2) & (z < 1.)], 1); L[f"{j * 30 / 2.16:.1f}"] = [round(float(np.median(v)), 2), round(float(v.max()), 1)]
    out["lines"] = L; out["loud"] = loud(np.load(ucl.OUT / f"eeg26/sub{i}-scan01.npz")["eeg"].astype(float)); return json.dumps(out)


if __name__ == "__main__":
    import multiprocessing as mp, ucl
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=1) as p: Q = [json.loads(l) for l in p.imap(one, ucl.IDS)]
    for q in Q: print(q["id"], "names", q["names"], "| ecg", q["ecg"], "| lines, median and highest channel", q["lines"], "| loud", q["loud"])
    t = [q["names"] for q in Q]; f = lambda k: sum(q[k] for q in t)
    print("names:", f("channels"), "channels; best place its own", f("own"), ", a neighbour", f("neighbour"), ", further away", sum(len(q["far"]) for q in t), "; pairs that point at each other", [c for q in t for c in q["swapped"]], "; swapped on purpose", f("planted"), "found", f("found"))
    e = [q["ecg"] for q in Q]; print("heart channel:", min(q["per_minute"] for q in e), "to", max(q["per_minute"] for q in e), "beats per minute; wave", min(q["wave_uv"] for q in e), "to", max(q["wave_uv"] for q in e), "uV; r of a single beat with the average wave, median per person, lowest", min(q["r_single_beat"] for q in e), "; beats unlike it", sum(q["unlike"] for q in e), "of", sum(q["beats"] for q in e))
    print("lines, median over people of the median channel:", {k: round(float(np.median([q["lines"][k][0] for q in Q])), 2) for k in Q[0]["lines"]}, "highest channel of anybody:", {k: max(q["lines"][k][1] for q in Q) for k in Q[0]["lines"]})
    v = np.array([q["loud"] for q in Q]); print("loud stretches, median and highest over people: first segment over a median one", np.median(v[:, 0]).round(2), v[:, 0].max().round(2), "; its share after 80 s", np.median(v[:, 1]).round(2), v[:, 1].max().round(2), "; share of the last mean from segments over 500 uV", np.median(v[:, 2]).round(3), v[:, 2].max().round(3))
