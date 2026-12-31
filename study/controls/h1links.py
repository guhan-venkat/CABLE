"""Predictions for the new sites in one layout, so that ../model/versus.py and takeout.py read them (links and one conversion, no scores).
    python h1links.py        writes ~/w/sites/{h1,h2}/{siren,sparcnet,mel2,unebolt}/ucl.npz and ~/w/sites/{k2a,k2b}/{...}/odd.npz: run -> volumes 12 to the end x 7"""
import os; from pathlib import Path
import numpy as np
R = Path("/data/out/newsites"); O = Path("/home/ubuntu/w/sites"); SEVEN = [59, 44, 57, 53, 24, 46, 64]
for t, site, mel in (("h1", "ucl", "h1_mlp_runz"), ("h2", "ucl", "h2_mlp_runz"), ("k2a", "odd", None), ("k2b", "odd", None)):
    nets = R / ("nets" if site == "ucl" else "nets_k2")
    for n in ("siren", "sparcnet"): d = O / t / n; d.mkdir(parents=True, exist_ok=True); np.savez(d / f"{site}.npz", **dict(np.load(nets / n / f"new_{t}.npz")))
    if mel: d = O / t / "mel2"; d.mkdir(parents=True, exist_ok=True); np.savez(d / f"{site}.npz", **dict(np.load(R / "mel" / f"{mel}.npz")))
z = np.load(R / "une/h1.npz"); d = O / "h1/unebolt"; d.mkdir(parents=True, exist_ok=True); np.savez(d / "ucl.npz", **{f"ucl:{k.split('|')[1]}": z[k][z[k[:-1] + "sel"] >= 12][:, SEVEN] for k in z.files if k.startswith("test|") and k.endswith("|p")})
for t, f in (("k2a", "h1_mlp_runz"), ("k2b", "h2_mlp_runz")): d = O / t / "mel2"; d.mkdir(parents=True, exist_ok=True); np.savez(d / "odd.npz", **dict(np.load(R / "mel_k2" / f"{f}.npz")))
d = O / "k2a/unebolt"; d.mkdir(parents=True, exist_ok=True); np.savez(d / "odd.npz", **dict(np.load(R / "une/k2.npz")))      # already volumes 12 to the end x 7
for p in sorted(O.glob("*/*/*.npz")): q = np.load(p); print(p.relative_to(O), len(q.files), q.files[0], q[q.files[0]].shape)
