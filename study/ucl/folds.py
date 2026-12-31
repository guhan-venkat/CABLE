"""Run list and folds of the UCL set. Read from the EEG files alone and the fMRI files alone (motion, gaps); nothing here relates the two.
    python folds.py UCL_DIR OUT_DIR       -> OUT_DIR/ucl_folds.json (same keys as the files of ../fmri/folds2.py) and OUT_DIR/ucl_runs.json (one entry per run)
Fold rule: that of the registered ds000116 folds (experiments/bridge009/b9splits4.py). Shuffle the people, 6 folds, 3 validation people drawn
from the others. Seed 945, the digits of the dataset's id 94c5t. Exclusion rule: maximum framewise displacement above 3 mm, mean above 0.5 mm,
or fewer than half of the 0.8 s bins usable."""
import json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ucl import HOLD, VU26
U, OUT = Path(sys.argv[1]), Path(sys.argv[2]); SEED = 945; rows, excluded = [], {}
NOTE = {"32": "EEG file ends 52 ms before the end of volume 299, the reason why all runs stop at volume 298", "36": "F8, AF8 and FT10 swing slowly (0.1 to 0.35 Hz) and fail the size rule, the other channels left out fail the place rule; T8 swings too, passes it, and causes the bins that are not usable",
        "38": "the person moves or blinks in the first 3 s: the window of volume 8 is 1.5 times its clean version. Not scanner noise, and not scored"}
for p in sorted((U / "eeg").glob("*.npz")):
    i = p.name[4:6]; run = f"sub{i}-scan01"; e, f, z = np.load(p), np.load(U / f"fmri/{p.name}"), np.load(U / f"cache3/sub-{i}-run1.npz"); fd = f["fd"][HOLD:]; ok = np.isfinite(z["v26_cf2"]).all(1)
    rows.append(dict(run=run, volumes=len(z["Ynb"]), tr=float(f["tr"]), eeg_seconds=round(e["eeg"].shape[1] / float(e["sfreq"]), 3), eeg_channels=len(e["channels"]), left_out=[str(c) for c in e["dropped"]], rebuilt_in_26=[c for c in VU26 if c not in set(map(str, e["channels"]))], heart_rate=round(60 / float(np.median(np.diff(e["rpeaks"]))), 1),
                     bins=len(ok), usable_bins=round(float(ok.mean()), 4), bins_over_500_uV=int((~ok[2:]).sum()), mean_fd_mm=round(float(fd.mean()), 3), max_fd_mm=round(float(fd.max()), 2), tsnr=round(float(f["tsnr"]), 1), mask_overlap=round(float(f["dice"]), 3), **({"note": NOTE[i]} if i in NOTE else {})))
    if fd.max() > 3 or fd.mean() > .5: excluded[run] = f"max FD {fd.max():.1f} mm, mean {fd.mean():.2f} mm"
    elif ok.mean() < .5: excluded[run] = f"usable EEG bins {ok.mean():.2f} < 0.5"
runs = [r["run"] for r in rows if r["run"] not in excluded]; person = lambda n: n.split("-scan")[0]; subs = sorted({person(n) for n in runs}); order = subs[:]; random.Random(SEED).shuffle(order); folds, i = [], 0
for j, k in enumerate(len(order) // 6 + (q < len(order) % 6) for q in range(6)):
    te = order[i:i + k]; i += k; va = random.Random(SEED + j).sample([s for s in subs if s not in te], 3)
    folds.append(dict(name=f"ucl_{j:02d}", test_people=sorted(te), val_people=sorted(va), test=[n for n in runs if person(n) in te], val=[n for n in runs if person(n) in va]))
t = [n for q in folds for n in q["test"]]; assert sorted(t) == runs and all(q["val"] and not set(q["test"]) & set(q["val"]) for q in folds)
OUT.mkdir(parents=True, exist_ok=True); (OUT / "ucl_folds.json").write_text(json.dumps(dict(runs=runs, excluded=excluded, folds=folds), indent=1) + "\n"); (OUT / "ucl_runs.json").write_text("[\n" + ",\n".join(" " + json.dumps(r) for r in rows) + "\n]\n")
print(len(runs), "runs,", len(subs), "people, excluded:", excluded or "none"); [print(q["name"], "test", [person(n) for n in q["test"]], "val", [person(n) for n in q["val"]]) for q in folds]
