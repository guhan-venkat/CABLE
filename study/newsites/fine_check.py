"""Are the trainings of nets_fine.py the same ones as those of H3?   python fine_check.py NETS_H3 NETS_H3_FINE
Every sixth score on the stopping people must equal the stored score of that epoch. Then: at how many steps each network was best, and what the finer look gains on the stopping people."""
import glob, json, sys
import numpy as np
rows, worst = [], 0.
for f in sorted(glob.glob(f"{sys.argv[2]}/*_m01_s*/h3_*.json")):
    a, b = json.load(open(f.replace(sys.argv[2], sys.argv[1]))), json.load(open(f)); assert (a["fitted_on"], a["stopped_on"], a["data"], a["windows"]) == (b["fitted_on"], b["stopped_on"], b["data"], b["windows"])
    v = b["val_r"][5::6]; n = min(len(v), len(a["val_r"])); d = np.abs(np.array(v[:n]) - a["val_r"][:n]).max(); worst = max(worst, d); s = a["windows"] // 64
    rows.append((a["model"], a["split"], a["seed"], n, d, (a["best_epoch"] + 1) * s, (b["best_epoch"] + 1) * s / 6, max(a["val_r"]), max(b["val_r"])))
for r in rows: print("%-13s %-8s seed %-6d %2d epochs compared, largest difference %.4f | best at step %5.0f, finer look %5.0f | r of the stopping people %.4f -> %.4f" % r)
g = np.array([r[8] - r[7] for r in rows]); print(f"{len(rows)} networks, largest difference of a score {worst:.4f}; the finer look gains {g.mean():+.4f} on the stopping people (0 to {g.max():.4f}); best at a median of {np.median([r[5] for r in rows]):.0f} steps before, {np.median([r[6] for r in rows]):.0f} now")
