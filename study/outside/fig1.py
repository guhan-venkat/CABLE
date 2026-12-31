"""The locked figure fig.py with another layout (room for the legend, labels that do not cover points). Same files, same numbers.   python fig1.py RESULTDIR OUT.png [version: plain|n]"""
import csv, json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from scipy.stats import t as tdist
D = Path(sys.argv[1]); ver = "" if len(sys.argv) < 4 or sys.argv[3] == "plain" else "." + sys.argv[3]; INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"; COL = dict(out="#257de0", off="#f47230", on="#00b894"); NAME = dict(out="EEG outside the scanner", off="EEG inside, scanner off", on="EEG during fMRI")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.linewidth": .7, "axes.spines.top": False, "axes.spines.right": False})
C = {}
for r in csv.DictReader(open(D / "cycle.csv")): C.setdefault(r["course"], []).append([float(r["second"]), float(r["mean"]), float(r["se"]), int(r["people"])])
C = {k: np.array(v) for k, v in C.items()}; M = list(csv.DictReader(open(D / "map.csv"))); res = json.load(open(D / "results.json"))
fig, ax = plt.subplots(2, 2, figsize=(7.1, 5.6)); ax = ax.ravel()
def band(a, k, c, z): x = C[k]; h = tdist.ppf(.975, x[0, 3] - 1) * x[:, 2]; a.fill_between(x[:, 0], x[:, 1] - h, x[:, 1] + h, color=c, alpha=.16, lw=0, zorder=z); a.plot(x[:, 0], x[:, 1], color=c, lw=2, solid_capstyle="round", zorder=z + 1)
top = max((np.abs(C[k][:, 1]) + 2.15 * C[k][:, 2]).max() for k in ("real", *[k + ver for k in COL])) * 1.12; high = top * 1.38
for a, k, l in zip(ax, ("out", "off", "on"), "abc"):
    a.axvspan(20, 40, color="#f3f3f3", lw=0, zorder=0); a.axhline(0, color=GRID, lw=.8, zorder=1); real = "real" if k != "on" else "real, people of on"; band(a, real if real in C else "real", INK, 2); band(a, k + ver, COL[k], 4); a.set_xlim(0, 39); a.set_ylim(-top, high); a.set_xticks([0, 10, 20, 30, 39]); a.set_xticklabels(["0", "10", "20", "30", "39"]); a.set_xlabel("Seconds in the cycle"); a.set_ylabel("Cuneus signal (SD units)")
    a.text(.98, .97, NAME[k], transform=a.transAxes, ha="right", va="top", color=INK); a.text(29.5, -top * .97, "flicker", ha="center", va="bottom", color=SOFT); a.text(10, -top * .97, "rest", ha="center", va="bottom", color=SOFT); a.text(-.17, 1.02, l, transform=a.transAxes, fontweight="bold", fontsize=10, color=INK)
    a.plot([], [], color=INK, lw=2, label="real fMRI"); a.plot([], [], color=COL[k], lw=2, label="predicted"); a.legend(loc="upper left", frameon=False, handlelength=1.4, borderaxespad=.1, labelcolor=INK)
a = ax[3]; x = np.array([float(r["real"]) for r in M]); y = np.array([float(r["predicted rest out"]) for r in M]); n = [r["region"] for r in M]; a.axhline(0, color=GRID, lw=.8, zorder=1); a.axvline(0, color=GRID, lw=.8, zorder=1); a.scatter(x, y, s=30, color=COL["out"], edgecolor="white", linewidth=.8, zorder=3); a.set_xlabel("Real response to the flicker (SD units)"); a.set_ylabel("Predicted from outside EEG"); a.text(-.17, 1.02, "d", transform=a.transAxes, fontweight="bold", fontsize=10, color=INK)
q = res["map"]["rest out"]; a.text(.02, .98, f"64 regions, r = {q['r_group_mean']:.2f}", transform=a.transAxes, ha="left", va="top", color=INK)
lo, hi = y.min(), y.max(); a.set_ylim(lo - .08 * (hi - lo), hi + .2 * (hi - lo))
for m, dx, ha in (("Occipital pole", -6, "right"), ("Inferior occipital gyrus", -6, "right"), ("Calcarine cortex posterior", -6, "right"), ("Cuneus", 6, "left")): i = n.index(m); a.annotate(m, (x[i], y[i]), xytext=(dx, 0), textcoords="offset points", ha=ha, va="center", fontsize=7, color=SOFT)
fig.tight_layout(w_pad=2, h_pad=1.6); fig.savefig(sys.argv[2], dpi=220, facecolor="white"); print("saved", sys.argv[2])
