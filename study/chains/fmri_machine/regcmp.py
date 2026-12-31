import numpy as np
a, b = [np.load(f"/data/out/i/{d}/c3_00.npz") for d in ("reg18", "reg23")]; ks = sorted(a.files); print(len(ks), "keys in the locked code,", len(b.files), "in the new; same names:", set(ks) == set(b.files))
d = {k: np.nanmax(np.abs(a[k] - b[k])) if a[k].size else 0 for k in ks if k in b.files}; print("largest difference", max(d.values()), "nan patterns equal", all((np.isnan(a[k]) == np.isnan(b[k])).all() for k in d))
