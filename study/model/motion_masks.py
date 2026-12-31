"""Real head-movement patterns for the gap test: which volumes would be thrown away in the ds003768 scans that moved a lot. No EEG and no fMRI signal is read, only head movement.
    python motion_masks.py FMRI2_DIR OUT.npz
A volume is hidden when the head moved more than .5 mm (framewise displacement) at it, or right before or after it. Kept: scans where that hides 20 to 60% of the volumes."""
import sys; from pathlib import Path
import numpy as np
out = {}
for d in ("rest", "sleep"):
    for p in sorted((Path(sys.argv[1]) / d).glob("*.npz")):
        b = np.load(p)["fd"] > .5; m = b.copy(); m[1:] |= b[:-1]; m[:-1] |= b[1:]; m = m[12:]
        if .2 <= m.mean() <= .6: out[f"{d}_{p.stem}"] = m
np.savez_compressed(sys.argv[2], **out); L = []
for m in out.values(): e = np.diff(np.r_[0, m.astype(int), 0]); L += list(np.where(e == -1)[0] - np.where(e == 1)[0])
print(len(out), "scans of", len({k.split("-")[1] for k in out}), "people; share hidden", round(float(np.mean([m.mean() for m in out.values()])), 3), "| stretches", len(L), "length in volumes, percentiles 10 25 50 75 90 100:", np.percentile(L, [10, 25, 50, 75, 90, 100]))
