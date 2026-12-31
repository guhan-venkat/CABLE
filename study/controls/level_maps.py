"""Inputs of the networks for V3 and V7 of the protocol.
    python level_maps.py lev  SET OUT     CABLE's features without whitening (arm `level` of arms.py: average reference, same bands, own running mean and SD), in the layout of ../fair/nets_maps.py: OUT/lev/{nb,c3,c4,nat}/{scan}.npz
    python level_maps.py arr7 SET OUT     targets alone, seven signals: OUT/{nb,...}/{scan}.npz as nets.py reads them
    python level_maps.py arr6 SET OUT     six regions after the global signal has been regressed out over the scored volumes of the scan
SET as in cablea.py (C1a, C3, C4); RESTAS=nat for the NATVIEW runs, which are stored in the layout of ds003768."""
import os, sys; from pathlib import Path
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np, arms, cablea as C
FROZEN = C.MEM["m01"]
def main(what, set_, out):
    d = {"C1a": "nb", "C3": os.environ.get("RESTAS", "c3"), "C4": "c4"}[set_]; o = Path(out) / ("lev/" + d if what == "lev" else d); o.mkdir(parents=True, exist_ok=True); n = 0
    if what == "lev":
        for r in arms.load(set_, "level"):
            X = C.b9lib.featurize({"fa_cf2": r["x1"], "rc_cc7_2": r["x2"], "valid": r["valid"]}, FROZEN).astype(np.float32); assert np.isfinite(X).all(), r["run"]; r.pop("x1"), r.pop("x2"); np.savez(o / f"{r['run'].split(':')[-1]}.npz", X=X, valid=r["valid"], tr=r["tr"], k=C.CFG["K"], source="arms.py level"); n += 1
    else:
        for r in arms.RUNS(set_, ["cf2"]):
            y = r["Ynb"].astype(float)
            if what == "arr6": g = np.c_[np.ones(len(y)), y[:, 6]]; b = np.linalg.lstsq(g[C.FIRST:], y[C.FIRST:, :6], rcond=None)[0]; y = y[:, :6] - g @ b; y /= y[C.FIRST:].std(0) / r["Ynb"][C.FIRST:, :6].std(0)      # same size as the regions had
            np.savez(o / f"{r['run'].split(':')[-1]}.npz", sel=np.arange(len(y)), ev=np.zeros(len(y), int), y65=y.astype(np.float32), seven=np.arange(y.shape[1])); n += 1
    print(what, set_, n, "scans", flush=True)
if __name__ == "__main__": main(*sys.argv[1:4])
