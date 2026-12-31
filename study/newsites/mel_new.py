"""Second version of the MEL network (and of its ridge) for H1 and H2: Morlet energies of 16 s, trained on NeuroBOLT (h1) or NeuroBOLT + ds003768 rest (h2), tested on UCL.
Fitting is b9mel.mel_fit_predict as in ../fair/corrected.py; the energies come from corrected.energies (SCALE train or runz); the network is the average of five trainings.
    EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds MORLET=/data/newsites/morlet python mel_new.py SPLITS_DIR OUT          (hub; one process)
With NEW=odd: the same models tested on ds000116 (K2), the evidence root and the Morlet folder must then hold that set; UCL is predicted beside it as a check.
Writes OUT/{h1,h2}_{mlp,ridge}_{train,runz}.npz: scan -> volumes 12 to the end x 7. Prints no score of a test person."""
import json, os, sys, time; from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "2")
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.abspath(__file__)) + "/stub", "/data/newsites/model"]
import numpy as np
from cablea import source
import corrected, b9mel
if __name__ == "__main__":
    import torch; torch.set_num_threads(2); S = json.load(open(f"{sys.argv[1]}/nets.json")); NEW = os.environ.get("NEW"); SETS = ("nb", "rest", "ucl") + ((NEW,) if NEW else ()); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    Y = {f"{d}:{r['run']}": r["Ynb"].astype(float) for d in SETS for r in source(d, ["cf2"])}; print({d: (len(v), "SD of the targets", round(float(np.mean([y[12:].std(0).mean() for y in v])), 3)) for d in SETS for v in [[y for k, y in Y.items() if k.startswith(d + ":")]]}, flush=True)
    place = dict(nb="C1a", rest="C3", ucl="UCL", odd="C4")
    if NEW: [q["test"].extend(sorted(k for k in Y if k.startswith(NEW + ":"))) for q in S.values()]
    for scale in ("train", "runz"):
        os.environ["SCALE"] = scale; D = {}
        for k in sorted(set(sum([v for q in S.values() for v in q.values()], []))):
            d, run = k.split(":"); x = corrected.energies(place[d], run); assert len(x) == len(Y[k]) and np.isfinite(x).all() and np.abs(x[12:]).sum(1).min() > 0, (k, x.shape, Y[k].shape); D[k] = dict(X=x, Y=Y[k])
        for h in ("h1", "h2"):
            q = S[f"new|{h}"]; assert not {n.split("-scan")[0] for n in q["train"] + q["val"]} & {n.split("-scan")[0] for n in q["test"]}
            for kind in ("ridge", "mlp"):
                p = out / f"{h}_{kind}_{scale}.npz"
                if p.exists(): continue
                t = time.time(); R = b9mel.mel_fit_predict(D, q["train"], q["val"], q["test"], kind); assert all(len(R[s][0]) == len(Y[s]) - 12 for s in q["test"])
                v = b9mel.mel_fit_predict(D, q["train"], q["val"], q["val"], kind) if kind == "ridge" else None      # ridge: score on the stopping people, for the log only
                np.savez(p, **{s: np.asarray(R[s][0], np.float32) for s in q["test"]}); print(p.name, len(q["train"]), "scans train,", len(q["val"]), "stop,", len(q["test"]), "test", *([f"r on the stopping people {np.mean([b9mel.pr(a, b).mean() for a, b, *_ in v.values()]):.3f}"] if v else []), f"{time.time()-t:.0f} s", flush=True)
    print("MEL_DONE", flush=True)
