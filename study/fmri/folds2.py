"""Fold files for the corrected fMRI: the registered folds with the same people; runs re-selected by the registered motion rule on the correct displacement.
    python folds2.py FMRI2_DIR EEG_RUNS_JSON OUT_DIR        rule: maximum framewise displacement <= 3 mm and mean <= 0.5 mm
Every fold also names its people (test_people, val_people), as registered: a person who lost all rest runs to the motion rule can still have sleep runs. sub04-scan02 of ds000116, left out so far because the hosted
file is damaged, is used from the intact copy in the first release. A run that is no picture of a brain is refused (temporal signal-to-noise of the 64 regions, see `noise`)."""
import json, sys; from pathlib import Path
import numpy as np
FM, HAVE, OUT = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True); SRC = Path("/data/code/bridge009/results"); log = {}
def short(stem): s, r = stem.split("-run"); return f"sub{int(s.split('-')[1]):02d}-scan{int(r):02d}"
def noise(g, normal): return g.std() > 10 * normal                              # clean global signal: SD 3 to 5 in every good run, 155 in the damaged one
NORMAL = {d: float(np.median([np.load(p)["roi"][:, -1].std() for p in (FM / d).glob("*.npz")])) for d in ("rest", "oddball", "sleep") if (FM / d).exists()}
def passed(set_):
    ok, bad = [], {}
    for p in sorted((FM / set_).glob("*.npz")):
        z = np.load(p); fd = z["fd"]; n = short(p.stem) if "-run" in p.stem else p.stem
        if n not in HAVE[set_]: bad[n] = "no EEG"
        elif noise(z["roi"][:, -1], NORMAL[set_]): bad[n] = "image is noise"
        elif fd.max() > 3 or fd.mean() > .5: bad[n] = f"max {fd.max():.1f} mm, mean {fd.mean():.2f} mm"
        else: ok.append(n)
    return ok, bad
for set_, f in (("rest", "c3_folds.json"), ("oddball", "c4_folds.json")):
    if not (FM / set_).exists(): continue
    d = json.loads((SRC / f).read_text()); ok, bad = passed(set_); new_ex = {}; old = set(d["runs"]); per = lambda names: {n.split("-scan")[0] for n in names}; new = dict(d, runs=ok, folds=[], excluded=new_ex)
    for q in d["folds"]: te, va = per(q["test"]), per(q["val"]); new["folds"].append(dict(q, test_people=sorted(te), val_people=sorted(va), test=[n for n in ok if n.split("-scan")[0] in te], val=[n for n in ok if n.split("-scan")[0] in va]))
    t = [n for q in new["folds"] for n in q["test"]]; assert len(t) == len(set(t)) == len(ok), (len(t), len(ok)); assert all(q["test"] and q["val"] and not per(q["test"]) & per(q["val"]) for q in new["folds"])
    (OUT / f).write_text(json.dumps(new)); log[set_] = dict(runs=len(ok), people=len(per(ok)), before=len(old), newly_dropped={n: bad[n] for n in sorted(old - set(ok))}, newly_added=sorted(set(ok) - old), dropped_people=sorted(per(old) - per(ok)))
if (FM / "sleep").exists(): ok, bad = passed("sleep"); (OUT / "sleep_runs.json").write_text(json.dumps(ok)); Q = json.loads((OUT / "c3_folds.json").read_text())["folds"]; T = [u for q in Q for u in q["test_people"]]; assert sorted(T) == sorted(set(T)) and {n.split("-scan")[0] for n in ok} <= set(T), "a person with sleep runs is in no test fold"; log["sleep"] = dict(runs=len(ok), people=len({n.split("-scan")[0] for n in ok}), dropped=bad)
(OUT / "log.json").write_text(json.dumps(log, indent=1)); print(json.dumps(log, indent=1))
