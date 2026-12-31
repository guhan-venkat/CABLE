"""CABLE's feature maps of one member, for the networks (nets.py --input m01). EEG only: no fMRI value is written or used.

  python nets_maps.py MEMBER SET OUT [CACHE3]        SET: nb (NeuroBOLT data), c3 (ds003768), c4 (ds000116), ucl. Needs EVIDENCE and the registered code
      CACHE3: folder with the feature files of c3, c4 or ucl (SCAN.npz of build/build.py, or sub-01-run2.npz). Default: the ones under EVIDENCE

OUT/MEMBER/SET/SCAN.npz   X      rows of 0.8 s x features, straight from b9lib.featurize (running z, 0.002 Hz high-pass, running z, equal block energy)
                          valid  rows with usable EEG
                          tr, k  seconds per volume, number of components CABLE keeps for this member
                          source the feature file it was made from, its size and time. A file made from another source stops the program: use a new OUT
Components, the running z of their scores, the limit of 3 and the lags follow in nets.py, because the components belong to the training people of a split."""
import os, re, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "2")
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ.get("BRIDGE009", str(Path(__file__).resolve().parents[2] / "experiments/bridge009")))
import b9lib, b9rev2

member, set_, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); cfg = b9rev2.FROZEN[member]; root = Path(b9rev2.EV) / "bridge009"; d = out / member / set_; d.mkdir(parents=True, exist_ok=True)
cache = Path(sys.argv[4]) if len(sys.argv) > 4 else root / dict(nb="feat2", c3="ds003768/cache3", c4="ds000116/cache3", ucl="ucl/cache3")[set_]
TR = dict(nb=2.1, c3=2.1, c4=2.0, ucl=2.16)[set_]


def scan(stem): m = re.fullmatch(r"sub-(\d+)[-_]run-?(\d+)", stem); return f"sub{int(m[1]):02d}-scan{int(m[2]):02d}" if m else stem
def runs():
    if set_ == "nb": yield from b9rev2.nb_runs(cfg["fams"]); return
    for f in sorted(cache.glob("*.npz")): z = np.load(f); yield dict({k: z["v26_" + k] for k in cfg["fams"]}, run=scan(f.stem), valid=np.isfinite(z["v26_cf2"]).all(1))      # the 26 channels of the NeuroBOLT data


src = {scan(f.stem): f"{f} {f.stat().st_size} {int(f.stat().st_mtime)}" for f in sorted(cache.glob("*.npz"))}; old = {p.stem: str(np.load(p)["source"]) for p in d.glob("*.npz") if not p.name.endswith(".tmp.npz")}
wrong = [n for n, v in old.items() if src.get(n) != v]; assert src, f"no feature files in {cache}"; assert not wrong, f"{d} holds maps made from other files, for example {wrong[0]}: {old[wrong[0]]}. Use a new OUT"
if set(src) - set(old):
    for r in runs():
        if r["run"] in old: continue
        X = b9lib.featurize(r, cfg).astype(np.float32); assert np.isfinite(X).all(), r["run"]; p = d / f"{r['run']}.npz"; tmp = p.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, X=X, valid=r["valid"], tr=TR, k=cfg["pca_k"], source=src[r["run"]]); os.replace(tmp, p)
print(f"MAPS_DONE {member} {set_}: {len(src)} scans in {d}, {len(old)} were there before", flush=True)
