"""S10: the ds003768 resting runs with targets from fMRI that was also cleaned with white-matter and fluid components (../fmri/compcor.py). Features unchanged; formulas of ../fmri/retarget.py.
    python cc_evidence.py [roi|plain]      writes WORK/ev_cc[_plain]/bridge009/ds003768/cache3/{run}.npz; plain: the same scans without the components, a check (must score like the stored targets)"""
import json, os, sys; from pathlib import Path
import numpy as np
sys.path[:0] = ["/data/code/bridge009", os.environ.get("RETARGET", "/data/code/fmri_cc")]
from retarget import targets
kind = sys.argv[1] if len(sys.argv) > 1 else "roi"; W = Path(os.environ.get("WORK", "/home/ubuntu/w")); SRC = Path("/sleep/evidence4/bridge009/ds003768/cache3"); OUT = W / ("ev_cc" if kind == "roi" else "ev_cc_plain") / "bridge009/ds003768/cache3"; OUT.mkdir(parents=True, exist_ok=True); R = []
for n in json.loads(Path("/data/folds2/c3_folds.json").read_text())["runs"]:
    p = next(q for q in (SRC / f"{n}.npz", SRC / f"sub-{n[3:5]}-run{int(n[-2:])}.npz") if q.exists()); z = np.load(p); f = np.load(W / f"fmri_cc/rest/sub-{n[3:5]}-run{int(n[-2:])}.npz", allow_pickle=True); new = targets(f[kind], f["roi_names"], len(z["Ynb"]), 2.1); assert new["Ynb"].shape == z["Ynb"].shape
    np.savez(OUT / p.name, **{k: z[k] for k in z.files if k in ("valid", "v26_cf2", "v26_fa_cf2", "v26_rc_cc7_2")}, **new); R.append([np.corrcoef(new["Ynb"][12:, j], z["Ynb"][12:, j])[0, 1] for j in range(7)])
R = np.array(R); print(kind, len(R), "runs; r between the new and the stored targets, mean per signal", R.mean(0).round(3), "lowest", R.min().round(3)); q = W / f"ev_cc{'' if kind == 'roi' else '_plain'}/bridge009/heart"; q.exists() or q.symlink_to("/sleep/evidence4/bridge009/heart")
