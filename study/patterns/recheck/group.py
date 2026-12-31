"""Group numbers from the maps of own.py, next to those of patterns.json.   python group.py nb|rest OWN.npz patterns.json"""
import json, sys
import numpy as np
from scipy import stats
set_, own, pj = sys.argv[1:4]; J = json.load(open(pj)); key = dict(nb="neurobolt", rest="ds003768")[set_]; z = np.load(own); D = z["D"]; runs = [str(r) for r in z["runs"]]; people = sorted({r[:5] for r in runs}); n = len(people); np.set_printoptions(linewidth=220, precision=3, suppress=True)
SIG = J["signals"]; CH = J["channels"]; arms = [("real", 7), ("cable", 7), ("siren", 7), ("sparcnet", 7), ("mel", 7), ("real_in", 6), ("cable_in", 6), ("loud", 1), ("idx", 1), ("real_heart", 7), ("real_sham", 7)]
Z = z["Z"]; P = np.stack([np.nanmean(Z[[i for i, r in enumerate(runs) if r[:5] == p]].astype(np.float64), 0) for p in people]); assert np.isfinite(P).all(); at = {}; k = 0      # scans averaged inside a person first
for a, m in arms: at[a] = slice(k, k + m); k += m
R = np.stack([z["r"][[i for i, r in enumerate(runs) if r[:5] == p]].mean(0) for p in people]); print(set_, len(runs), "scans", n, "people; scans per person", np.bincount([sum(r[:5] == p for r in runs) for p in people]).tolist())
print("r of the predictions by signal", R.mean(0).round(3), "mean", round(float(R.mean()), 4), "| patterns.json", list(J["numbers"][key]["r_of_predictions"].values()))
pos = D > 1.6; dl = D[pos]; assert np.allclose(dl, J["delay_s"]); G = P[..., pos]; like = lambda a, b: float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1]); M = J["maps"][key]
print("\nWHOLE MAPS, mine against patterns.json (r x 1000 there): r over 17,732 cells, largest gap")
for a, nm in (("cable", "model"), ("real", "measured")):
    for j, s in enumerate(SIG): o = np.array(M[nm]["r1000"][j]).reshape(572, 31) / 1000; m = np.tanh(G[:, at[a]][:, j].mean(0)); print(f"  {nm:9s}{s:10s} r {like(o, m):.4f}  gap {np.abs(o - m).max():.3f}  mean |r| mine {np.abs(m).mean():.4f} theirs {np.abs(o).mean():.4f}")
print("\nCELLS: channel, band, signal, delay: mine | theirs | t, people with the sign")
cells = [("Pz", 9, "cuneus", 8.05), ("Pz", 11, "cuneus", 8.05), ("Pz", 19, "cuneus", 8.05), ("P4", 11, "thalamus", 4.05), ("FT10", 11, "thalamus", 4.05), ("O1", 9, "thalamus", 4.05), ("Oz", 3, "global", 4.05), ("Fp1", 1, "global", 3.25)]
for c, lo, s, d in cells:
    i = 22 * CH.index(c) + (lo - 1) // 2; q = int(np.argmin(np.abs(dl - d))); j = SIG.index(s)
    for a, nm in (("cable", "model"), ("real", "measured")): v = G[:, at[a]][:, j, i, q]; print(f"  {c:5s}{lo:2d}-{lo + 2:2d} Hz {s:9s}{d:5.2f} s {nm:9s} {np.tanh(v.mean()):+.3f} | {M[nm]['r1000'][j][CH.index(c)][(lo - 1) // 2][q] / 1000:+.3f} | t {stats.ttest_1samp(v, 0).statistic:+.1f}, {int((np.sign(v) == np.sign(v.mean())).sum())}/{n}")
def bh(v):
    t = v.mean(0) / (v.std(0, ddof=1) / np.sqrt(n)); p = 2 * stats.t.sf(np.abs(t), n - 1); return stats.false_discovery_control(p.ravel()).reshape(p.shape) <= .05
print("\nSHARE OF SIGNIFICANT CELLS, people as units: mine | theirs")
for a, nm in (("cable", "raw|pred"), ("real", "raw|real"), ("cable_in", "raw|pred_in"), ("real_in", "raw|real_in"), ("real_heart", "heart|real" if set_ == "rest" else "body|real"), ("real_sham", "sham|real")):
    print(f"  {a:11s}", " ".join(f"{s} {bh(G[:, at[a]][:, j]).mean():.3f}|{J['numbers'][key]['significant'][nm][s]['any']:.3f}" for j, s in enumerate(SIG[: at[a].stop - at[a].start])))
if len(runs) > n:                                                            # what the number of significant cells would be if scans were taken as units
    S = Z[:, at["real"]][..., pos].astype(np.float64); t = S.mean(0) / (S.std(0, ddof=1) / np.sqrt(len(S))); p = 2 * stats.t.sf(np.abs(t), len(S) - 1); print("  scans as units, measured:", " ".join(f"{s} {(stats.false_discovery_control(p[j].ravel()) <= .05).mean():.3f}" for j, s in enumerate(SIG)))
print("\nMODEL MAP AGAINST MEASURED MAP, all cells (z averaged over people): mine | theirs, then other models and two signals without any training")
mv = J["numbers"][key]["model_vs_real"]; real = G[:, at["real"]].mean(0)
print("  cable     ", " ".join(f"{s} {like(G[:, at['cable']][:, j].mean(0), real[j]):.3f}|{mv['raw'][s]['group'][0]:.3f}" for j, s in enumerate(SIG)))
for a in ("siren", "sparcnet", "mel"): print(f"  {a:10s}", " ".join(f"{s} {like(G[:, at[a]][:, j].mean(0), real[j]):.3f}" for j, s in enumerate(SIG)))
for a in ("loud", "idx"): print(f"  {a:10s}", " ".join(f"{s} {like(G[:, at[a]][:, 0].mean(0), real[j]):+.3f}" for j, s in enumerate(SIG)))
print("  global signal removed: cable", " ".join(f"{s} {like(G[:, at['cable_in']][:, j].mean(0), G[:, at['real_in']][:, j].mean(0)):.3f}|{mv['in'][s]['group'][0]:.3f}" for j, s in enumerate(SIG[:6])))
sc = lambda m: (lambda q: q - q.mean(0))(m.reshape(26, 22, -1)); print("  scalp pattern only: cable", " ".join(f"{s} {like(sc(G[:, at['cable']][:, j].mean(0)), sc(real[j])):.3f}|{mv['scalp'][s]['group'][0]:.3f}" for j, s in enumerate(SIG)))
for a in ("siren", "sparcnet", "mel"): print(f"  scalp pattern only: {a:9s}", " ".join(f"{s} {like(sc(G[:, at[a]][:, j].mean(0)), sc(real[j])):.3f}" for j, s in enumerate(SIG)))
X = np.array([[like(G[:, at["cable"]][:, i].mean(0), real[j]) for j in range(7)] for i in range(7)]); off = X[~np.eye(7, dtype=bool)]; print("  model map of one signal, measured map of ANOTHER: median", round(float(np.median(off)), 3), "range", off.min().round(3), off.max().round(3))
po = [CH.index(c) for c in J["posterior"]]; W = dict(early=[1, 2, 3, 4], late=[5, 6, 7, 8]); B = dict(alpha=[4, 5], theta=[1, 2], delta=[0], beta=[8, 9, 10])
print("\nPOSTERIOR MEANS, z [95% t interval], people with the sign: mine | theirs")
for a, nm in (("cable", "raw|pred"), ("real", "raw|real"), ("cable_in", "raw|pred_in"), ("real_in", "raw|real_in"), ("real_heart", "heart|real" if set_ == "rest" else "body|real"), ("real_sham", "sham|real")):
    for b, w, s in (("alpha", "late", "cuneus"), ("alpha", "early", "thalamus"), ("alpha", "late", "thalamus"), ("theta", "early", "global"), ("delta", "early", "global")):
        j = SIG.index(s)
        if j >= at[a].stop - at[a].start: continue
        v = G[:, at[a]][:, j].reshape(n, 26, 22, -1)[:, po][:, :, B[b]][..., W[w]].mean((1, 2, 3)); h = stats.t.ppf(.975, n - 1) * v.std(ddof=1) / np.sqrt(n); o = J["numbers"][key]["facts"][nm][b][w][s]; print(f"  {a:11s}{b:6s}{w:6s}{s:9s} {v.mean():+.3f} [{v.mean() - h:+.3f}, {v.mean() + h:+.3f}] {int((np.sign(v) == np.sign(v.mean())).sum())}/{n} | {o[0]:+.3f} [{o[1]:+.3f}, {o[2]:+.3f}] {o[3]}")
print("\nMEAN |r| over cells, mean of 7 signals: ", " ".join(f"{a} {np.abs(np.tanh(G[:, at[a]].mean(0))).mean():.4f}" for a, _ in arms))
print("\nCOURSES over delay (posterior mean; negative = EEG after the volume)\n  D      ", D[::2])
for a in ("real", "cable"):
    for b, s in (("alpha", "cuneus"), ("alpha", "thalamus"), ("theta", "global"), ("delta", "global")): print(f"  {a} {b} {s}", P[:, at[a]][:, SIG.index(s)].reshape(n, 26, 22, -1)[:, po][:, :, B[b]].mean((0, 1, 2))[::2].round(3))
