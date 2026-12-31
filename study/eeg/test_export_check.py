"""Known-answer test of export_check.py. One good file of NeuroBOLT's authors is copied 14 times: once untouched, and 13 times with one planted fault. Each fault must break the rule meant for it, the untouched copy none.
  python test_export_check.py FOLDER [PROCESSES]        NeuroBOLT environment; FOLDER is a scratch folder (1.1 GB)"""
import os, sys, json, subprocess, numpy as np, pandas as pd, mne
mne.set_log_level("ERROR"); root, procs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1; D = os.environ.get("NEUROBOLT_DATA", "/data/evidence/neurobolt_data"); src, TR = "sub01-scan01", 2.1; here = os.path.dirname(os.path.abspath(__file__))
FAULTS = [("none", None), ("data of C3 and C4 swapped", "EEG in the file"), ("channels in another order", "26 channels"), ("EEG 1000 times too large", "units"), ("one trigger missing", "one trigger"), ("triggers 2.0 s apart", "one trigger"), ("fMRI rows one volume late", "fMRI rows"),
          ("first volume 30 times too large", "scan ends"), ("T8 dead", "no dead or wild"), ("EEG three seconds short", "windows: first"), ("two region names swapped", "64 region names"), ("TP10 thirty times too large", "no dead or wild"), ("file at 200 Hz", "file at 250"), ("one region constant", "no missing")]
for d in ("EEG", "fMRI_difumo", "src"): os.makedirs(f"{root}/{d}", exist_ok=True)
raw = mne.io.read_raw_eeglab(f"{D}/EEG/{src}_eeg.set", preload=True); f = pd.read_pickle(f"{D}/fMRI_difumo/{src}_difumo64_roi.pkl"); sf = raw.info["sfreq"]; names = [n.replace("'", "") for n in raw.ch_names]; X = raw.get_data(); on = np.array([o for o, d in zip(raw.annotations.onset, raw.annotations.description) if d == "R149"]); at = names.index
for k in range(len(FAULTS)):
    st = f"sub{51 + k}-scan01"; x, o, nm, g = X.copy(), on.copy(), list(names), f.copy()
    if k in (1, 2): x[[at("C3"), at("C4")]] = x[[at("C4"), at("C3")]]
    if k == 2: nm[at("C3")], nm[at("C4")] = "C4", "C3"
    if k == 3: x *= 1000
    if k == 4: o = np.delete(o, 300)
    if k == 5: o = np.arange(len(on)) * 2.0
    if k == 6: g = pd.DataFrame(np.roll(f.to_numpy(), 1, 0), columns=f.columns)
    if k == 7: x[:, :int(TR * sf)] *= 30
    if k == 8: x[at("T8")] *= 1e-3
    if k == 9: x = x[:, :-int(3 * sf)]; o = o[o < x.shape[1] / sf]
    if k == 10: c = list(f.columns); c[3], c[4] = c[4], c[3]; g.columns = c
    if k == 11: x[at("TP10")] *= 30
    if k == 13: g.iloc[:, 5] = 3.0
    r = mne.io.RawArray(x, mne.create_info(nm, sf, "eeg")); k == 12 and r.resample(200); r.set_annotations(mne.Annotations(o, 0, ["R149"] * len(o))); mne.export.export_raw(f"{root}/EEG/{st}_eeg.set", r, fmt="eeglab", overwrite=True); g.to_pickle(f"{root}/fMRI_difumo/{st}_difumo64_roi.pkl")
    np.savez(f"{root}/src/{st}_eeg.npz", eeg=X.astype(np.float32), channels=names); np.savez(f"{root}/src/{st}_fmri.npz", roi=f.to_numpy(), roi_names=np.array([str(c) for c in f.columns]))
out = root + "/rows.jsonl"; os.path.exists(out) and os.remove(out)
P = [subprocess.Popen([sys.executable, here + "/export_check.py", "run", root, str(TR), out, "--eeg", root + "/src/{stem}_eeg.npz", "--fmri", root + "/src/{stem}_fmri.npz", "--of", str(procs), "--part", str(i)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for i in range(procs)]; [p.wait() for p in P]
sys.argv = ["x"]; sys.path.insert(0, here); from export_check import RULES
rows = {r["scan"]: r for r in map(json.loads, open(out))}; bad = 0
for k, (fault, rule) in enumerate(FAULTS):
    r = rows[f"sub{51 + k}-scan01"]; broken = [n for n, _, t, _ in RULES if "error" not in r and t(r) is False]; ok = "error" not in r and (not broken if rule is None else any(n.startswith(rule) for n in broken)); bad += not ok; print("ok  " if ok else "FAIL", fault, "->", broken or "nothing broken")
print("VERDICT", "PASS" if not bad else f"FAIL: {bad}"); sys.exit(bool(bad))
