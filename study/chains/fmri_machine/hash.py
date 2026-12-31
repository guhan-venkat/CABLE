import numpy as np, sys, hashlib, glob, os
for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    z = np.load(f); print(os.path.basename(f), " ".join(f"{k.split('|')[0]}:{float(np.abs(z[k].astype(float)).sum()):.4f}" for k in sorted(z.files) if k.split("|")[0] in ("ens", "m01", "m07", "nostate") )[:260])
