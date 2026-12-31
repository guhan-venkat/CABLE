"""Which runs and people are used: decided from head motion, EEG artefact flags and the alignment of the fMRI only.   python exclude.py       writes runs_used.json and runs.csv here
Rules (PROTOCOL_twoday.md): out are eye-tracker calibrations (peer), runs without EEG or fMRI, runs with a displacement above 3 mm or a mean above .5 mm, runs with less than half of the EEG bins usable,
runs whose brain mask overlaps the fMRI by less than .85 (Dice). A person is tested when both days keep at least 3 runs and 10 minutes (volumes 12 on)."""
import csv, json, sys, datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import runs as N
D = Path("/data/nat"); rows, keep = [], []; when = {}
for r in N.runs(True):
    n = r["run"]; row = dict(run=n, volumes=r["dim"][3], triggers=r.get("n_trig", ""), why="")
    if r.get("segs"): d = datetime.datetime.strptime(r["segs"][0][:14], "%Y%m%d%H%M%S"); k = (N.person(n), N.session(n)); when[k] = min(d, when.get(k, d))
    e, f, c = D / f"eeg/log/{n}.json", D / f"fmri/{n}.npz", D / f"cache3/{n}.npz"
    if r["task"] == "peer": row["why"] = "eye-tracker calibration, too short"
    elif not e.exists(): row["why"] = "no EEG"
    elif not f.exists() or not c.exists(): row["why"] = "no fMRI or features"
    else:
        g, z, q = json.load(open(e)), np.load(f), np.load(c); ok = float(np.isfinite(q["v26_cf2"]).all(1).mean()); row.update(grid_from=g["from_"], start_vs_first_volume=round((r["s1"][0] - g["p0"]) / 10500, 3) if r["s1"] else "", volumes_used=len(q["Ynb"]), mean_fd=round(float(z["fd"].mean()), 3), max_fd=round(float(z["fd"].max()), 2), tsnr=float(z["tsnr"]), dice=float(z["dice"]), eeg_usable=round(ok, 3), bad_channels=" ".join(g["bad"]), beats_agree=g["both"], pulse=g["hr"])
        w = ["motion"] * bool(z["fd"].max() > 3 or z["fd"].mean() > .5) + ["EEG"] * bool(ok < .5) + ["alignment"] * bool(z["dice"] < .85); row["why"] = " ".join(w)
        if not w: keep.append(n)
    rows.append(row)
days, between, drop = {}, {}, {}
for p in sorted({N.person(n) for n in keep}):
    s = [2, 3] if p == "nat17" else [1, 2]; L = [[n for n in keep if N.person(n) == p and N.session(n) == x] for x in s]; m = [sum(len(np.load(D / f"cache3/{n}.npz")["Ynb"]) - 12 for n in l) * 2.1 / 60 for l in L]
    if min(map(len, L)) >= 3 and min(m) >= 10: days[p] = s; between[p] = (when[p, s[1]].date() - when[p, s[0]].date()).days
    elif all(L): drop[p] = [list(map(len, L)), m]
json.dump(dict(runs=sorted(keep), days=days, days_between=between), open(HERE / "runs_used.json", "w"), indent=0); K = list(max(rows, key=len)); w = csv.DictWriter(open(HERE / "runs.csv", "w"), K, restval=""); w.writeheader(); w.writerows(rows)
print(len(rows), "runs,", len(keep), "used,", len({N.person(n) for n in keep}), "people,", len(days), "tested on two days; not tested although two days exist:", drop); from collections import Counter; print(Counter(r["why"] for r in rows)); print({p: [between[p], [sum(N.person(n) == p and N.session(n) == x for n in keep) for x in days[p]]] for p in days}); [print(r["run"], r["why"], r["mean_fd"], r["max_fd"], r["eeg_usable"], r["dice"]) for r in rows if r["why"] and "mean_fd" in r]
