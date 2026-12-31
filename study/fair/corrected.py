"""The registered comparison on the two external data sets, registered code unchanged, on whatever targets and folds EVIDENCE and FOLDS point to.
    EVIDENCE=/data/evidence2 FOLDS=/data/folds2 python corrected.py SET OUTDIR PROCS [methods] [inputs]
SET      C3 (ds003768 rest) | C4 (ds000116) | UCL (zeroshot only: it has no registered folds) | C1a, C1b (NeuroBOLT; here only mel2_ridge and mel2_mlp, the other rows are the registered ones)
methods  cable (12 frozen members, training + validation people), cable_like (training people only), mel_ridge, mel_mlp, zeroshot (trained on all NeuroBOLT data, 26 channels),
         mel2_ridge, mel2_mlp (second version of MEL: Morlet energies of MORLET/{nb,c3,c4}/{run}.npz, made by `simple.py cache`; SCALE=train or runz, runz = running z-score of the scan's own past; the network is the average of five)
inputs   v26 (the 26-channel layout every network needs) and/or native
Saves the predictions of every scan (volumes 12 on) and the targets, one file per method, input and fold."""
import json, os, sys, time; from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "2")
sys.path[:0] = [str(Path(__file__).resolve().parent / "stub"), os.environ.get("BRIDGE009", "/data/code/bridge009")]                # stub: the registered files import Modal, which is not used here
import numpy as np
EV, FO = Path(os.environ.get("EVIDENCE", "/data/evidence")), Path(os.environ.get("FOLDS", "/data/code/bridge009/results")); PLACE = {"C3": "ds003768", "C4": "ds000116", "UCL": "ucl"}; TRS = {"C3": 2.1, "C4": 2.0, "UCL": 2.16, "C1a": 2.1, "C1b": 2.1}; DATA = {}
def load(set_, inp):
    if set_ in ("C1a", "C1b"): return [dict(run=f.stem, Ynb=np.load(f)["Ynb"]) for f in sorted((EV / "bridge009/mel").glob("*.npz"))]
    import b9c3, b9c4; root = EV / "bridge009" / PLACE[set_] / "cache3"; first = next(iter(sorted(root.glob("*.npz"))), None); assert first, f"no files in {root}"
    m = b9c3 if "-run" in first.stem else b9c4; m.ROOT = str(root); out = m.load_ext("v26_" if inp == "v26" else "")                    # the two readers differ only in the file names they expect (sub-01-run1 or sub01-scan01)
    if set_ != "UCL": ok = set(json.loads((FO / f"{set_.lower()}_folds.json").read_text())["runs"]); lost = ok - {r["run"] for r in out}; assert not lost, f"runs of the folds without a file: {sorted(lost)}"; out = [r for r in out if r["run"] in ok]
    return out
def energies(set_, run): sys.path[:0] = [str(Path(__file__).resolve().parent)]; import simple; x = np.load(simple.CACHE / ("nb" if set_.startswith("C1") else set_.lower()) / f"{run}.npz")["g"].astype(float); return np.nan_to_num(simple.runz(x) if os.environ.get("SCALE", "runz") == "runz" else x)      # volumes without 16 s of EEG (before volume 8) are never fitted or scored
def job(a):
    set_, method, inp, fold, out = a; p = Path(out) / f"{method}_{inp}_{fold['name']}.npz"
    if p.exists(): return p.name, 0, None
    import b9confirm, b9lib, b9mel; t0 = time.time(); runs = DATA[inp]; b9lib.TR = TRS[set_]; te = [r["run"] for r in runs if r["run"] in fold["test"]]; va = [r["run"] for r in runs if r["run"] in fold["val"]]
    if method == "zeroshot":
        b9lib.TR = 2.1; nb = DATA["nb"]; al = nb + runs; b9confirm.KS = list(range(12, min(len(r["Ynb"]) for r in runs))); P, _ = b9confirm.ours_predict(al, list(range(len(nb))), list(range(len(nb), len(al))), test_tr=TRS[set_]); te = [r["run"] for r in runs]
    elif method.startswith("cable"):
        b9confirm.KS = list(range(12, min(len(r["Ynb"]) for r in runs))); drop = set(te) | (set(va) if method == "cable_like" else set()); P, _ = b9confirm.ours_predict(runs, [i for i, r in enumerate(runs) if r["run"] not in drop], [i for i, r in enumerate(runs) if r["run"] in te])
    else:
        import torch; torch.set_num_threads(2); X = (lambda r: r["mel"]) if method.startswith("mel_") else (lambda r: energies(set_, r["run"])); d = {r["run"]: {"X": X(r), "Y": r["Ynb"].astype(float)} for r in runs}; res = b9mel.mel_fit_predict(d, [s for s in d if s not in te and s not in va], va, te, method.split("_")[1]); P = {s: v[0] for s, v in res.items()}
    Y = {r["run"]: r["Ynb"] for r in runs}; sc = {s: b9lib.corr_cols(P[s], Y[s][12:12 + len(P[s])].astype(float)) for s in te}; np.savez(p, **{f"p|{s}": np.asarray(P[s], np.float32) for s in te}, **{f"y|{s}": Y[s][12:12 + len(P[s])] for s in te}, **{f"r|{s}": sc[s] for s in te}); return p.name, round(time.time() - t0), round(float(np.mean([v.mean() for v in sc.values()])), 4)
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); methods = (sys.argv[4] if len(sys.argv) > 4 else "cable,cable_like,mel_ridge,mel_mlp,zeroshot").split(","); inputs = (sys.argv[5] if len(sys.argv) > 5 else "v26").split(","); Path(out).mkdir(parents=True, exist_ok=True)
    for i in inputs: DATA[i] = load(set_, i)
    if "zeroshot" in methods:
        import b9rev2; b9rev2.EV = str(EV); DATA["nb"] = b9rev2.nb_runs(sorted({f for m in __import__("b9confirm").FROZEN.values() for f in m["fams"]}))
    assert set_ != "UCL" or methods == ["zeroshot"], "UCL has no registered folds"; F = [] if set_ == "UCL" else json.loads((FO / "confirm_splits.json").read_text())[set_] if set_.startswith("C1") else json.loads((FO / f"{set_.lower()}_folds.json").read_text())["folds"]; assert not set_.startswith("C1") or all(m.startswith("mel2") for m in methods), "C1: only mel2"; F = [f for f in F if not os.environ.get("ONLY") or f["name"] in os.environ["ONLY"].split(",")]; J = [(set_, m, i, f, out) for m in methods for i in inputs for f in (F if m != "zeroshot" else [dict(name="all", test=[], val=[])]) if not (m == "zeroshot" and i != "v26")]
    print(set_, len(J), "jobs", {k: len(v) for k, v in DATA.items()}, flush=True)
    with mp.get_context("fork").Pool(procs, maxtasksperchild=1) as pool:                                       # fork: the loaded features are shared, not copied
        for x in pool.imap_unordered(job, J): print(x, flush=True)
    print("SET_DONE", set_, flush=True)
