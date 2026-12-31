"""The whole way from the EEG of a site that the weights have never seen: cable.py on the 26-channel recordings against the predictions of the training code and against the measured fMRI.
    python test_site.py WEIGHTS.npz PREDICTIONS.npz KEY EEG_DIR FEATURE_DIR TR [HEART_DIR]"""
import sys, time
from pathlib import Path
import numpy as np
import cable
w, pred, key, eeg, feat, tr = sys.argv[1:7]; tr = float(tr); hearts = sys.argv[7] if len(sys.argv) > 7 else None; model = cable.load(w); P = np.load(pred) if pred != "none" else None; R, A = {}, []
z_ = lambda x: (x - x.mean(0)) / x.std(0); corr = lambda a, b: (z_(a) * z_(b)).mean(0)
for f in sorted(Path(eeg).glob("*.npz")):
    s, n = f.stem.split("-scan"); q = Path(feat) / f"sub-{s[3:]}-run{int(n)}.npz"
    if not q.exists(): continue
    Y = np.load(q)["Ynb"].astype(float); z = np.load(f); t = time.time(); y = cable.predict(model, z["eeg"], float(z["sfreq"]), tr, len(Y), np.load(f"{hearts}/{f.stem}.npz")["t"] if hearts else ())[12:]; t = time.time() - t; r = corr(y, Y[12:]).mean(); R.setdefault(s, []).append(r); k = [k for k in (P.files if P is not None else []) if k.startswith(key + "|") and k.endswith(f.stem)]
    if k: A.append(corr(y, P[k[0]]).min())
    print(f.stem, f"r with the measured fMRI {r:.4f}", f"lowest agreement with the training code {A[-1]:.6f}" if k else "", f"{1000 * t / len(Y) * .8 / tr:.1f} ms per row", flush=True)
print(f"{len(R)} people, mean r {np.mean([np.mean(v) for v in R.values()]):.4f}", f"lowest agreement {min(A):.6f}" if A else "")
