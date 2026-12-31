"""The seven signals of the NeuroBOLT data before the authors' 0.15 Hz filter, from the released region files.   python -I raw7.py [EVIDENCE]
Writes EVIDENCE/bridge009/raw7/{run}.npy (volumes x 7) after checking that filtering them gives exactly the targets that are scored,
EVIDENCE/bridge009/y65/{run}.npy (volumes x 65, filtered: 64 regions in the order of the file, then the clean global signal) and raw65/{run}.npy (the same, unfiltered).
Files that exist are compared, not written again."""
import glob, os, sys, numpy as np, pandas as pd
from scipy.signal import butter, filtfilt
E = sys.argv[1] if len(sys.argv) > 1 else "/data/evidence"; O = f"{E}/bridge009/raw7"; [os.makedirs(f"{E}/bridge009/{q}", exist_ok=True) for q in ("raw7", "y65", "raw65")]; bad = 0; order = None
def put(p, a):
    a = a.astype(np.float32)
    if os.path.exists(p): assert np.array_equal(np.load(p), a), p
    else: np.save(p, a)
R = ["cuneus", "heschl’s gyrus", "middle frontal gyrus anterior", "precuneus anterior", "putamen", "thalamus", "global signal clean"]
for f in sorted(glob.glob(f"{E}/neurobolt_data/fMRI_difumo/*.pkl")):
    n = os.path.basename(f).split("_")[0]; m = f"{E}/bridge009/mel/{n}.npz"
    if not os.path.exists(m): continue
    d = pd.read_pickle(f); c = {str(x).lower().replace("'", "’"): x for x in d.columns}; Y = d[[c[r] for r in R]].to_numpy(float); t = np.load(m)["Ynb"]; F = filtfilt(*butter(5, .15 / (.5 / 2.1), "low"), Y, axis=0); F = F - F.mean(0); F = F / np.quantile(np.abs(F), .95, axis=0); e = float(np.abs(F[:len(t)] - t).max()); bad += e > 1e-4
    put(f"{O}/{n}.npy", Y[:len(t)]); k = [x for x in d.columns if "global signal" not in str(x).lower()] + [c["global signal clean"]]; assert len(k) == 65 and order in (None, k); order = k
    F = filtfilt(*butter(5, .15 / (.5 / 2.1), "low"), d[k].to_numpy(float), axis=0); F = F - F.mean(0); put(f"{E}/bridge009/y65/{n}.npy", (F / np.quantile(np.abs(F), .95, axis=0))[:len(t)]); put(f"{E}/bridge009/raw65/{n}.npy", d[k].to_numpy(float)[:len(t)])
open(f"{E}/bridge009/y65/names.txt", "w").write("\n".join(map(str, order)))
print(len(os.listdir(O)), "scans, scans that do not give the scored target:", bad)
