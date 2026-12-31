"""unfiltered seven signals of NATVIEW under the run names of Part M; every run is matched by its filtered signals"""
import json, sys
from pathlib import Path
import numpy as np
A, B = Path("/data/natg/ev/bridge009/nat"), Path("/data/natm/ev/bridge009/ds003768"); names = json.load(open("/data/natm/names.json")); (B / "raw7").mkdir(exist_ok=True); ok = 0
print([p.name for p in sorted(A.iterdir())][:5], len(names)); src = {p.stem: p for p in (A / "cache3").glob("*.npz")}; print(list(src)[:3], len(src)); dst = sorted((B / "cache3").glob("*.npz")); print(dst[0].stem, len(dst))
for f in dst:
    n = f.stem; k = names[n]; g = src.get(k)
    if g is None: print("no source", n, k); continue
    z, y = np.load(g), np.load(f)["Ynb"]; raw = z["Yraw"] if "Yraw" in z.files else np.load(A / f"raw7/{g.stem}.npy"); assert z["Ynb"].shape == y.shape and np.abs(z["Ynb"] - y).max() < 1e-6 and len(raw) == len(y), (n, k); np.save(B / f"raw7/{f.stem}.npy", raw); ok += 1
print("linked", ok, "of", len(dst))
