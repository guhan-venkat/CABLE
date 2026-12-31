"""How much of the cleaned EEG still comes and goes with the heartbeat, the same measure for every data set.
    python heart_left.py OUT.json PROCS NAME=FOLDER ...        FOLDER: npz files with eeg, rpeaks, trig (250 Hz), or for NeuroBOLT the folder of the .set files; RUNS=file with one run name per line keeps only those files; BEATS_NB: folder of the beats that heart.py found in the ECG of the NeuroBOLT data
Share: the power of one band is averaged over the beats at 12 phases of the heart cycle; 1 - (mean of the three lowest phases) / (mean of all), minus the same for beats moved by random amounts (comes_and_goes in quality768.py). Zero = nothing locked to the heart.
Median electrode of a run, runs averaged inside a person, median and quartiles over people."""
import glob, json, os, sys; from multiprocessing import Pool; from pathlib import Path
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/data/code/eeg", "/data/natg/code/eeg"]
import numpy as np
from quality768 import comes_and_goes, bp, B
def load(f):
    if f.endswith(".set"):
        import mne
        raw = mne.io.read_raw_eeglab(f, preload=True, verbose="ERROR"); assert float(raw.info["sfreq"]) == 250; run = Path(f).name.replace("_eeg.set", ""); on = raw.annotations; t0 = min(o for o, d in zip(on.onset, on.description) if d.strip() == "R149")
        keep = [i for i, c in enumerate(raw.ch_names) if c.upper() not in ("ECG", "EKG", "EOG1", "EOG2", "EMG1", "EMG2", "EMG3", "VEOG", "HEOG") and not c.upper().startswith(("EOG", "EMG", "ECG", "CWL"))]; r = (np.load(f"{os.environ['BEATS_NB']}/{run}.npz")["t"] + t0) * 250
        e = raw.get_data()[keep]; a = int(t0 * 250); return e[:, a:], r - a, [raw.ch_names[i] for i in keep]
    z = np.load(f, allow_pickle=True); p = np.sort(np.asarray(z["rpeaks"], float)); p = p * 250 if np.median(np.diff(p)) < 10 else p; return z["eeg"], p, [str(c) for c in z["channels"]]
def one(f):
    try:
        x, r, ch = load(f); x = np.asarray(x, float); m = slice(1000, x.shape[1] - 1000); r = r[(r > 1000) & (r < x.shape[1] - 1000)] - 1000; sd = bp(x, 1, 45)[:, m].std(1); ok = (sd > .2 * np.median(sd)) & (sd < 5 * np.median(sd))
        return Path(f).name.replace("_eeg.set", "").replace(".npz", ""), {b: float(np.median(comes_and_goes(bp(x, lo, hi)[ok][:, m], r))) for b, (lo, hi) in B.items()}, int(ok.sum()), len(r)
    except Exception as e: return Path(f).name, repr(e), 0, 0
if __name__ == "__main__":
    out = {}
    for a in sys.argv[3:]:
        name, d = a.split("="); F = sorted(glob.glob(d + "/*.set") or glob.glob(d + "/*.npz")); K = os.environ.get("RUNS"); keep = set(open(K).read().split()) if K else None
        if keep: F = [f for f in F if Path(f).name.replace("_eeg.set", "").replace(".npz", "") in keep]
        with Pool(int(sys.argv[2])) as p: res = p.map(one, F, chunksize=1)
        bad = [q for q in res if not isinstance(q[1], dict)]; print(name, len(res), "files,", len(bad), "failed", bad[:2]); who = {}
        for n, q, _, _ in res:
            if isinstance(q, dict): who.setdefault(n.replace("_run", "-scan").split("-scan")[0], []).append([q[b] for b in B])
        P = np.array([np.mean(v, 0) for v in who.values()]); out[name] = dict(people=len(P), runs=len(res) - len(bad), bands=list(B), median=np.median(P, 0).round(4).tolist(), quartiles=np.quantile(P, [.25, .75], axis=0).round(4).tolist(), runs_={n: q for n, q, _, _ in res if isinstance(q, dict)})
        print("   " + "  ".join(f"{b} {np.median(P[:, i]):.3f} [{np.quantile(P[:, i], .25):.3f}, {np.quantile(P[:, i], .75):.3f}]" for i, b in enumerate(B)), f" over {len(P)} people", flush=True)
    json.dump(out, open(sys.argv[1], "w"))
