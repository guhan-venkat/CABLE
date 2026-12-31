"""Checks a folder of network exports before any network is trained on it (rules and reasons: export_check.md). EEG alone and fMRI alone: nothing here relates the two.
Every scan goes through NeuroBOLT's own loader; UnEBOLT's loader gives the same windows. Run it in the NeuroBOLT environment (mne 1.4.2):
  python export_check.py run FOLDER TR OUT.jsonl --folds FOLDS.json --eeg PATTERN --fmri PATTERN [--of N --part K] [STEM ...]
  python export_check.py report OUT.jsonl
FOLDER holds EEG/{stem}_eeg.set and fMRI_difumo/{stem}_difumo64_roi.pkl with stem = sub01-scan01. FOLDS.json has the list "runs": each of them must be there.
PATTERN says where the export came from, {stem}, {s:02d} and {r} are filled in: --eeg .../sub-{s:02d}_run-{r}.npz (eeg in volts, channels), --fmri .../sub-{s:02d}-run{r}.npz (roi, roi_names)."""
import os, sys, json, glob, argparse
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
NB = os.environ.get("NEUROBOLT", "/data/audit/rivals/NeuroBOLT"); AUTHORS = os.environ.get("NEUROBOLT_DATA", "/data/evidence/neurobolt_data")
CH = "FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 FPZ FZ CZ PZ POZ OZ FT9 FT10 TP9 TP10".split()
def bad_channels(r): m = np.median(r["sd"]); return {c: s for c, s in zip(CH, r["sd"]) if not .1 <= s / m <= 5}
# rule: (name, must = stop, look = look at the run and write down why it stays, test on the scan's record or None when not run, what the authors' 29 files give)
RULES = [("file at 250 Hz", "must", lambda r: r["sfreq"] == 250, "250"), ("26 channels, right names, right order", "must", lambda r: r["names_ok"], "yes"),
         ("one trigger per fMRI row, TR apart, first at 0 s", "must", lambda r: r["n_trig"] == r["n_vol"] and r["dt_err"] <= 1.01 / 250 and r["first_trig"] < .01, "575 and 575"),
         ("windows: first full one to the last volume, no gap", "must", lambda r: r["first"] == r["first_expected"] and r["last"] == r["n_vol"] - 1 and r["gaps"] == 0 and r["shape"] == [26, 3200], "8 to 574"),
         ("64 region names in the authors' order, cleaned global signal present", "must", lambda r: r["cols_ok"], "yes"), ("no missing or constant values", "must", lambda r: r["finite"], "yes"),
         ("EEG in the file equals the stored array, lag 0", "must", lambda r: None if "eeg_diff_uv" not in r else r["eeg_diff_uv"] < .01 and r["eeg_lag"] == 0, "-"),
         ("fMRI rows equal the current region series", "must", lambda r: None if "fmri_r" not in r else r["fmri_r"] > .99999, "-"),
         ("scan ends clean: end windows at most 1.3 times their clean version", "must", lambda r: r["end_ratio"] <= 1.3, "1.25 at worst"),
         ("no dead or wild channel: SD between .1 and 5 times the scan's median", "must", lambda r: not bad_channels(r), ".23 to 2.0"),
         ("units: median |x| 3 to 40 uV", "must", lambda r: 3 <= r["q50"] <= 40, "5.9 to 11.9"), ("99.9% of |x| below 300 uV", "look", lambda r: r["q999"] < 300, "55 to 296"),
         ("windows with a sample beyond 500 uV: at most 12%", "look", lambda r: r["over500"] <= .12, "0 to 11.8%"), ("power 45-70 Hz at most .38 of 13-30 Hz (scanner residue)", "look", lambda r: r["hf"] <= .38, ".05 to .38")]
def run(a):
    sys.path.insert(0, NB); import pandas as pd, mne; from scipy.signal import welch; from dataset_maker import preproc, get_datasets; mne.set_log_level("ERROR")
    read, REPLACE = mne.io.read_raw_eeglab, [0]
    def patched(f, *q, **k):                                          # second pass: the first and last two volumes become their neighbours played backwards
        raw = read(f, preload=True, **{x: v for x, v in k.items() if x != "preload"}); sf = raw.info["sfreq"]; n = int(round(REPLACE[0] * a.tr * sf))
        if n: x = raw._data; e = min(int(round(sum(d == "R149" for d in raw.annotations.description) * a.tr * sf)), x.shape[1]); x[:, :n] = x[:, n:2 * n][:, ::-1]; x[:, e - n:e] = x[:, e - 2 * n:e - n][:, ::-1]
        return raw
    get_datasets.mne.io.read_raw_eeglab = patched
    def windows(st, n):
        REPLACE[0] = n; raw, df, lab = get_datasets.download_vu_dataset(int(st[3:5]), int(st[-2:]), a.folder, output_eegmneraw=True); raw.load_data(); raw.filter(l_freq=.5, h_freq=None)
        d, ep = preproc.epoching_seq2one(raw, df.to_numpy().T.astype(float), -16, 0, "R149", ifnorm=0, crop=3200); return raw, df, np.stack(d["eeg"]), np.asarray(ep.selection)
    low = lambda L: [str(c).lower().replace("'", "’") for c in L]; ref = low(pd.read_pickle(sorted(glob.glob(AUTHORS + "/fMRI_difumo/*.pkl"))[0]).columns)[:64]
    stems = a.stems or a.folds and sorted(json.load(open(a.folds))["runs"]) or sorted(os.path.basename(f)[:-8] for f in glob.glob(a.folder + "/EEG/*_eeg.set")); rms = lambda X: np.sqrt((X ** 2).mean((1, 2)))
    def one(st):
        f = read(f"{a.folder}/EEG/{st}_eeg.set", preload=True); on = np.array([o for o, d in zip(f.annotations.onset, f.annotations.description) if d == "R149"]); raw, df, X, sel = windows(st, 0); _, _, M, _ = windows(st, 2); F = df.to_numpy(float); A = np.abs(X); x = raw.get_data() * 1e6
        fr, P = welch(x, 200, nperseg=800); band = lambda lo, hi: np.median(P[:, (fr >= lo) & (fr < hi)].mean(1)); sd = np.median(X.std(-1), 0); q = rms(X) / rms(M); ends = [0, 1, 2, 3, -2, -1]
        r = dict(scan=st, tr=a.tr, sfreq=f.info["sfreq"], names_ok=[n.replace("'", "").upper() for n in raw.ch_names] == CH, n_trig=len(on), n_vol=len(F), first_trig=float(on[0]), dt_err=float(np.abs(np.diff(on) - a.tr).max()), eeg_seconds=f.n_times / f.info["sfreq"],
                 first=int(sel[0]), first_expected=int(np.ceil(16 / a.tr - 1e-9)), last=int(sel[-1]), gaps=int((np.diff(sel) != 1).sum()), shape=list(X.shape[1:]), windows=len(sel), cols_ok=low(df.columns)[:64] == ref and "global signal clean" in low(df.columns), finite=bool(np.isfinite(X).all() and np.isfinite(F).all() and (F.std(0) > 0).all()),
                 end_ratio=round(float(q[ends].max()), 3), end_ratios={int(sel[i]): round(float(q[i]), 3) for i in ends}, sd=[round(float(v), 3) for v in sd], q50=round(float(np.median(A)), 2), q999=round(float(np.percentile(A, 99.9)), 1), over500=round(float((A.max((1, 2)) > 500).mean()), 4), hf=round(float(band(45, 70) / band(13, 30)), 3))
        fill = lambda p: p.format(stem=st, s=int(st[3:5]), r=int(st[-2:]))
        if a.eeg:
            z = np.load(fill(a.eeg)); ch = [str(c).replace("'", "").upper() for c in z["channels"]]; u = [n.replace("'", "").upper() for n in f.ch_names]; both = [n for n in CH if n in ch and n in u]; E, G = f.get_data() * 1e6, z["eeg"].astype(float) * 1e6; n = min(E.shape[1], G.shape[1]); E, G = E[[u.index(c) for c in both], :n], G[[ch.index(c) for c in both], :n]
            lag = {k: np.median([np.corrcoef(e[500 + k:n - 500 + k], g[500:n - 500])[0, 1] for e, g in zip(E, G) if g.std() > .5]) for k in range(-3, 4)}; r.update(eeg_diff_uv=float(np.abs(E - G).max()), eeg_lag=max(lag, key=lag.get), eeg_shared=len(both))
        if a.fmri: z = np.load(fill(a.fmri)); nm = low(z["roi_names"]); c = [i for i, k in enumerate(low(df.columns)) if k in nm]; n = min(len(F), len(z["roi"])); r["fmri_r"] = float(min(np.corrcoef(F[:n, i], z["roi"][:n, nm.index(low(df.columns)[i])].astype(float))[0, 1] for i in c)); r["fmri_shared"] = len(c)
        print(st, "windows", r["windows"], "end ratio", r["end_ratio"], "breaks:", [n for n, kind, t, _ in RULES if t(r) is False], flush=True); return r
    for st in stems[a.part::a.of]:
        try: r = one(st)
        except Exception as e: r = dict(scan=st, error=f"{type(e).__name__}: {e}"[:200]); print(st, "REFUSED", r["error"], flush=True)
        open(a.out, "a").write(json.dumps(r) + "\n")
def report(path):
    R = sorted((json.loads(l) for l in open(path)), key=lambda r: r["scan"]); E = [r for r in R if "error" in r]; R = [r for r in R if "error" not in r]; look = skipped = 0; bad = int(bool(E)); print(f"{path}: {len(R) + len(E)} scans")
    print(f"  {'STOP' if E else 'ok  '}  the authors' loader reads the file" + "".join(f"\n          {r['scan']}: {r['error']}" for r in E))
    for n, kind, t, ref in RULES:
        v = [t(r) for r in R]; miss = [r["scan"] for r, q in zip(R, v) if q is False]; none = sum(q is None for q in v); bad += bool(miss) and kind == "must"; look += bool(miss) and kind == "look"; skipped += none > 0
        print(f"  {('STOP' if kind == 'must' else 'look') if miss else 'SKIP' if none else 'ok  '}  {n} (authors: {ref})" + (f": {len(miss)} of {len(R)} scans, {', '.join(miss[:8])}{' ...' if len(miss) > 8 else ''}" if miss else f": not run for {none} scans, give --eeg and --fmri" if none else ""))
    w = {r["windows"] for r in R}; bad += len(w) > 1; print(f"  {'ok  ' if len(w) == 1 else 'STOP'}  same number of windows in every scan (UnEBOLT cuts its validation batches by it): {sorted(w)}"); d = {f"{r['scan']} {c}": s for r in R for c, s in bad_channels(r).items()}
    if d: print("  bad channels, SD in uV:", d)
    for k in sorted({k for r in R for k in r["end_ratios"]}, key=int):
        q = np.array([r["end_ratios"][k] for r in R if k in r["end_ratios"]])
        if (q > 1.3).any(): print(f"  ends: the window of volume {k} is {np.median(q):.2f} times its clean version (median), {q.max():.1f} at worst, above 1.3 in {(q > 1.3).sum()} scans;", "scored" if int(k) >= 12 else "trained on, not scored")
    print("VERDICT", f"STOP: {bad} rules broken" if bad else "NOT COMPLETE: the export was not compared with its source files" if skipped else "PASS", f"; {look} rules to look at" if look else ""); return bad + skipped
if __name__ == "__main__":
    if sys.argv[1] == "report": sys.exit(1 if report(sys.argv[2]) else 0)
    p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("folder"); p.add_argument("tr", type=float); p.add_argument("out"); p.add_argument("stems", nargs="*"); p.add_argument("--eeg", default=""); p.add_argument("--fmri", default=""); p.add_argument("--folds", default=""); p.add_argument("--of", type=int, default=1); p.add_argument("--part", type=int, default=0); run(p.parse_intermixed_args())
