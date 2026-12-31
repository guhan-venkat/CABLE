"""Contact sheet of the alignment images.   python sheet.py SET OUT.png [one run per person: first|all]     white line = brain mask; colours = six region maps"""
import sys; from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = sorted(Path(f"/data/fmri2/qc/{sys.argv[1]}").glob("*.npz"))
if len(sys.argv) < 4 or sys.argv[3] == "first": d = {}; [d.setdefault(p.stem.split("-run")[0].split("-scan")[0], p) for p in P]; P = list(d.values())
C = ["#ff5050", "#50d0ff", "#ffd040", "#70ff70", "#ff70ff", "#ffa040"]; n = len(P); cols = 4; rows = int(np.ceil(n / cols)); fig, ax = plt.subplots(rows, cols * 3, figsize=(cols * 4.2, rows * 1.55), facecolor="black"); ax = np.atleast_2d(ax)
for a in ax.ravel(): a.axis("off")
for i, p in enumerate(P):
    z = np.load(p); m, k, r = z["mean"].astype(float), z["mask"], z["maps"].astype(float); c = np.array(np.where(k)).mean(1).round().astype(int); r0, c0 = divmod(i, cols)
    for q, (ax_, s) in enumerate(((2, c[2]), (1, c[1]), (0, c[0]))):
        a = ax[r0, c0 * 3 + q]; t = lambda v: np.rot90(np.take(v, s, axis=ax_)); a.imshow(t(m), cmap="gray", vmin=0, vmax=1100, aspect="auto"); a.contour(t(k.astype(float)), [.5], colors="w", linewidths=.5)
        for j in range(6):
            v = t(r[j]); 
            if v.max() > .35 * r[j].max(): a.contour(v, [.35 * r[j].max()], colors=C[j], linewidths=.7)
    ax[r0, c0 * 3].set_title(p.stem, color="w", fontsize=6, loc="left", pad=1)
plt.subplots_adjust(0, 0, 1, .98, .01, .12); plt.savefig(sys.argv[2], dpi=110, facecolor="black"); print(n, "images")
