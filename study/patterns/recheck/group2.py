"""My relative-power and average-reference maps against theirs.   python group2.py OWN2.npz patterns.json neurobolt|ds003768"""
import json, sys
import numpy as np
from scipy.stats import t as T
z = np.load(sys.argv[1]); J = json.load(open(sys.argv[2])); name = sys.argv[3]; SIG = J["signals"]; D = np.array(J["delay_s"]); runs = z["runs"]; who = np.array([r[:5] for r in runs]); ppl = np.unique(who); Z = z["Z"]; assert np.allclose(z["D"], D, atol=.01), (z["D"][:3], D[:3])
M = np.stack([np.nanmean(Z[who == p], 0) for p in ppl]).reshape(len(ppl), 2, 14, 26, 22, len(D)); n = len(ppl); P = [J["channels"].index(c) for c in J["posterior"]]; BA = dict(alpha=[4, 5], beta=[8, 9, 10], theta=[1, 2], delta=[0]); W = dict(early=[1, 2, 3, 4], late=[5, 6, 7, 8]); tq = T.ppf(.975, n - 1)
def ci(v): return f"{np.tanh(v.mean()):+.3f} [{v.mean() - tq * v.std(ddof=1) / n ** .5:+.3f}, {v.mean() + tq * v.std(ddof=1) / n ** .5:+.3f}] {int((np.sign(v) == np.sign(v.mean())).sum())}/{n}"
def lim(t, q=.05): p = np.sort(2 * T.sf(np.abs(t).ravel(), n - 1)); k = np.nonzero(p <= q * np.arange(1, p.size + 1) / p.size)[0]; return T.isf(p[k[-1]] / 2, n - 1) - 1e-9 if len(k) else np.inf
print(name, len(runs), "scans", n, "people"); num = J["numbers"][name]; f = num.get("facts", {})
print("\nrelative power, posterior means: mine | theirs")
for a, o in (("pred", 7), ("real", 0)):
    for b, w, s in (("alpha", "late", 0), ("alpha", "early", 5), ("theta", "early", 6), ("beta", "late", 0)):
        v = M[:, 0, o + s][:, P][:, :, BA[b]][:, :, :, W[w]].mean((1, 2, 3)); th = f.get(f"rel|{a}", {}).get(b, {}).get(w, {}).get(SIG[s]); print(f"  {a:4s} {b:5s} {w:5s} {SIG[s]:9s} {ci(v)} | {th}")
print("\nrelative-power scalp maps of the figure, channels that pass (26 tests): mine | theirs"); sc = J["maps"][name]
for key, j, b, d in (("alpha, visual cortex, 8 s", 0, "alpha", 8.05), ("alpha, thalamus, 4 s", 5, "alpha", 4.05), ("theta, global signal, 4 s", 6, "theta", 4.05)):
    for nm, o in (("model_relative", 7), ("measured_relative", 0)): v = M[:, 0, o + j][:, :, BA[b]][..., int(np.argmin(np.abs(D - d)))].mean(2); t = v.mean(0) / (v.std(0, ddof=1) / n ** .5); print(f"  {nm:18s} {key:27s} {int((np.abs(t) >= lim(t)).sum())} | {sc[nm]['scalp'][key]['channels_significant']}")
print("\nr between my average-reference map and my reference-free relative map is not of interest; average reference against the plain FCz map (theirs, r x 1000), all cells, predicted then measured")
for nm, o in (("model", 7), ("measured", 0)): R = np.array(sc[nm]["r1000"], float).reshape(7, -1); print(f"  {nm:8s}", np.round([np.corrcoef(np.tanh(M[:, 1, o + s].mean(0)).ravel(), R[s])[0, 1] for s in range(7)], 3))
print("scalp maps with an average reference: channels that pass, and spread over channels (max - min of |r|) for alpha-cuneus 8 s and alpha-thalamus 4 s")
for nm, o in (("model", 7), ("measured", 0)):
    for j, d in ((0, 8.05), (5, 4.05)): v = M[:, 1, o + j][:, :, [4, 5]][..., int(np.argmin(np.abs(D - d)))].mean(2); t = v.mean(0) / (v.std(0, ddof=1) / n ** .5); r = np.tanh(v.mean(0)); print(f"  {nm:8s} {SIG[j]:9s} {int((np.abs(t) >= lim(t)).sum())}/26 pass, r {r.min():+.3f} to {r.max():+.3f}")
print("\nalertness index, mine against theirs over people:", round(float(np.corrcoef(np.array([z['alert'][who == p].mean() for p in ppl]), np.array(num.get("alert", [np.nan] * n), float) if "alert" in num else np.arange(n))[0, 1]), 3) if "alert" in num else "not in patterns.json")
