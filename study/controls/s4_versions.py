"""S4: ds000116 with the first and the corrected processing, crossed: EEG features and targets of either version in one evidence folder each.
    python s4_versions.py      writes WORK/ev_s4/{oo,on,no}/bridge009/ds000116/cache3/{run}.npz: first letter EEG, second fMRI, o = first version (October), n = corrected (nn = the evidence every other result uses)"""
import json, os; from pathlib import Path
import numpy as np
W = Path(os.environ.get("WORK", "/home/ubuntu/w")); V = dict(o=Path("/data/evidence/bridge009/ds000116/cache3"), n=Path("/data/ev116/bridge009/ds000116/cache3")); FE = ("valid", "v26_cf2", "v26_fa_cf2", "v26_rc_cc7_2", "v26_mel_zp", "roi_names", "channels"); FM = ("Ynb", "Y7")
for c in ("oo", "on", "no"):
    out = W / f"ev_s4/{c}/bridge009/ds000116/cache3"; out.mkdir(parents=True, exist_ok=True)
    for n in json.loads(Path("/data/folds2/c4_folds.json").read_text())["runs"]:
        e, f = np.load(V[c[0]] / f"{n}.npz"), np.load(V[c[1]] / f"{n}.npz"); assert len(e["valid"]) == len(f["Y7"]), n; np.savez(out / f"{n}.npz", **{k: e[k] for k in FE if k in e.files}, **{k: f[k] for k in FM})
    print(c, len(list(out.glob("*.npz"))))
