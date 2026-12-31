"""Networks of three widths that start from the voltage: r of every held-out person (PROTOCOL.md, Part AA).   python score_width.py OUT TARGETS RESULT.json
OUT/w{0.25,1,4}/siren_s42/{c3,c4,nat}_*.npz hold the predictions of volumes 12 to end (scan: volumes x 7), TARGETS/{rest,oddball,nat}/{scan}.npz the measured signals (Ynb).
r per scan and signal, mean of the seven signals, mean of a person's scans. Only sets in which every width has predicted every scan are written; the others are named on the screen without a score."""
import glob, json, sys
import numpy as np
OUT, TGT, RES = sys.argv[1:4]; WEIGHTS = {"0.25": 32231, "1": 439175, "4": 6721031}; SETS = {"ds003768": ("c3", "rest", 57, 32), "natview": ("nat", "nat", 158, 22), "ds000116": ("c4", "oddball", 102, 17)}
def corr(a, b): a, b = a - a.mean(0), b - b.mean(0); return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
r, done = {w: {} for w in WEIGHTS}, []
for s, (pre, folder, scans, people) in SETS.items():
    P = {}
    for w in WEIGHTS:
        P[w] = {}
        for f in sorted(glob.glob(f"{OUT}/w{w}/siren_s42/{pre}_*.npz")):
            z = np.load(f, allow_pickle=False)
            for k in z.files: assert k not in P[w], (w, k); P[w][k] = z[k]
    missing = {w: scans - len(q) for w, q in P.items()}
    if any(missing.values()): print(s, "scans missing by width:", missing, "- not scored"); continue
    assert len({tuple(sorted(q)) for q in P.values()}) == 1
    for w, q in P.items():
        per = {}
        for k, p in q.items():
            y = np.load(f"{TGT}/{folder}/{k}.npz")["Ynb"][12:]; assert p.shape == y.shape, (k, p.shape, y.shape); per.setdefault(k.split("-")[0], []).append(corr(p.astype(float), y.astype(float)).mean())
        assert len(per) == people, (s, len(per)); r[w][s] = {u: round(float(np.mean(v)), 6) for u, v in sorted(per.items())}
    done.append(s); print(s, {w: round(float(np.mean(list(r[w][s].values()))), 4) for w in r})
json.dump(dict(weights=WEIGHTS, sets=done, r=r), open(RES, "w"), indent=0)
