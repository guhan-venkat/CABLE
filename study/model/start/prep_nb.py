"""covariances of every row for the NeuroBOLT recordings.   python prep_nb.py OUTDIR PROCS [run ...]"""
import sys; from pathlib import Path; from multiprocessing import Pool
import numpy as np, mne; from warm import covs
COMMON = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fpz Fz Cz Pz POz Oz FT9 FT10 TP9 TP10".split()
def one(a):
    f, o = a; raw = mne.io.read_raw_eeglab(f, preload=True, verbose="ERROR"); sf = float(raw.info["sfreq"]); names = [c.replace("'", "").replace("FPz", "Fpz") for c in raw.ch_names]; x = raw.get_data(picks=[names.index(c) for c in COMMON]) * 1e6
    nb = int(np.floor(len([d for d in raw.annotations.description if d.strip() == "R149"]) * 2.1 / .8)); S, K = covs(x, sf, nb); np.savez(o, S=S, K=K); return Path(o).stem, sf, nb
if __name__ == "__main__":
    o = Path(sys.argv[1]); o.mkdir(parents=True, exist_ok=True); F = sorted(Path("/data/evidence/neurobolt_data/EEG").glob("*_eeg.set")); F = [f for f in F if len(sys.argv) < 4 or f.name.split("_eeg")[0] in sys.argv[3:]]
    with Pool(int(sys.argv[2])) as p:
        for r in p.imap_unordered(one, [(str(f), str(o / (f.name.split("_eeg")[0] + ".npz"))) for f in F]): print(*r, flush=True)
