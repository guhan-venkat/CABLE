"""Morlet energies of simple.py from the 26-channel files that build.py writes (eeg26/{run}.npz), without the detour over EEGLAB files. Same steps: 200 Hz, 0.5 Hz high-pass, 16 s before every volume.
    python morlet26.py EEG26_DIR OUT_DIR PROCS [REFERENCE_DIR]        with REFERENCE_DIR: compute the first two runs only and print the largest difference from the energies stored there"""
import os, sys
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
def one(a):
    import mne, simple
    src, dst = a; z = np.load(src); sf = float(z["sfreq"]); ch = [str(c) for c in z["channels"]]; assert [c.replace("'", "").upper() for c in ch] == simple.CH, ch
    raw = mne.io.RawArray(z["eeg"].astype(float) * 1e-6, mne.create_info(ch, sf, "eeg"), verbose="ERROR"); raw.resample(simple.FS, verbose="ERROR"); raw.filter(0.5, None, verbose="ERROR")
    g = simple.morlet(raw.get_data() * 1e6, np.round(z["trig"] * simple.FS).astype(int))
    if dst is None: return g
    t = Path(dst).with_suffix(f".{os.getpid()}.tmp.npz"); np.savez(t, g=g); os.replace(t, dst); return Path(dst).stem
if __name__ == "__main__":
    import multiprocessing as mp
    src, out, procs = sorted(Path(sys.argv[1]).glob("*.npz")), Path(sys.argv[2]), int(sys.argv[3])
    if len(sys.argv) > 4:
        for p in src[:2]: a, b = one((p, None)), np.load(Path(sys.argv[4]) / p.name)["g"]; ok = np.isfinite(a) & np.isfinite(b); print(p.stem, a.shape, b.shape, "same gaps", bool((np.isfinite(a) == np.isfinite(b)).all()), "largest difference", float(np.abs(a - b)[ok].max()), "r", float(np.corrcoef(a[ok], b[ok])[0, 1]))
        sys.exit()
    out.mkdir(parents=True, exist_ok=True); todo = [(p, out / p.name) for p in src if not (out / p.name).exists()]
    with mp.get_context("spawn").Pool(procs) as pool: n = len(list(pool.imap_unordered(one, todo)))
    print("MORLET_DONE", n, len(src))
