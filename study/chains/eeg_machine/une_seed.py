"""UnEBOLT with a second training seed in the people for whom it was run (NeuroBOLT, leave one person out): r of each seed and of their average"""
import glob, numpy as np
B = "/data/evidence/bridge009"; m = lambda s: np.load(f"{B}/mel/{s}.npz")["Ynb"][12:].astype(float)
def r(p, y): p, y = p - p.mean(0), y - y.mean(0); return float(((p * y).sum(0) / np.sqrt((p ** 2).sum(0) * (y ** 2).sum(0))).mean())
seven = np.load(glob.glob("/data/evidence/bridge009/ds000116/nbfmt/arr/*.npz")[0])["seven"] if glob.glob("/data/evidence/bridge009/ds000116/nbfmt/arr/*.npz") else None
for f in sorted(glob.glob("/data/out/keep/late/gpu*/une_s2026/nb/*.npz")):
    k = f.split("/")[-1]; z, a = np.load(f), np.load(f"/data/out/une_c1a/{k}"); keys = [q for q in z.files if q.startswith("test|") and q.endswith("|p")]; 
    if f.endswith("sub01.npz"): print(z.files[:6], z[keys[0]].shape)
    for q in keys:
        s = q.split("|")[1]; y = m(s); g = [x[q][:, 4 if x[q].shape[0] == len(y) + 4 else 0:] if 0 else x[q].astype(float) for x in (a, z)]; g = [x[-len(y):] for x in g]
        if g[0].shape[1] > 7:
            C = np.array([[np.corrcoef(g[0][:, j], y[:, i])[0, 1] for j in range(g[0].shape[1])] for i in range(7)])
        idx = seven if seven is not None and g[0].shape[1] > 7 else [59, 44, 57, 53, 24, 46, 64]
        print(s, "seed 12345", round(r(g[0][:, idx], y), 4), "seed 2026", round(r(g[1][:, idx], y), 4), "average", round(r((g[0][:, idx] / g[0][:, idx].std(0) + g[1][:, idx] / g[1][:, idx].std(0)), y), 4))
