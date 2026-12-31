"""NATVIEW as the fourth set of the comparison of models (Part M). Writes, for the 158 runs of the first day, everything in the layout of ds003768 (subNN-scanMM), so that all code runs unchanged under the label C3.
    python prepare.py OLD_EV OUT PROCS
OLD_EV  evidence folder of Parts G and J on the machine (nat/cache3, heart/nat)
OUT/ev/bridge009/{ds003768/cache3,heart/rest}   links under the new names       OUT/small/...   the same with targets and one small feature only (for scoring and for MEL)
OUT/eeg26, OUT/fmri                             26-channel EEG and fMRI for build.py net and une_prep.py
OUT/folds/c3_folds.json, splits.json, split_*.json   folds of Part M             OUT/names.json   new name -> old name"""
import json, os, sys; from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
sys.path[:0] = [str(Path(__file__).resolve().parent / "stub"), "/data/code/experiments/bridge009"]                 # stub: the registered files import Modal, which is not used here
import numpy as np
EEG, FMRI = Path("/data/nat/eeg"), Path("/data/nat/fmri")
def one(a):
    new, old, out = a; import b9ext; c = np.load(out / f"ev/bridge009/ds003768/cache3/{new}.npz"); n = len(c["Ynb"]); q = out / "small/bridge009/ds003768/cache3" / f"{new}.npz"; q.parent.mkdir(parents=True, exist_ok=True)
    np.savez(q, valid=c["valid"], Y7=c["Y7"], Ynb=c["Ynb"], v26_cf2=c["v26_cf2"], v26_mel_zp=np.zeros((len(c["Y7"]), 1), np.float32), roi_names=c["roi_names"], channels=c["channels"])
    e = np.load(EEG / f"{old}.npz"); f = np.load(FMRI / f"{old}.npz"); assert float(e["sfreq"]) == 250 and len(e["trig"]) >= n and len(f["roi"]) >= n, (old, n, len(e["trig"]), len(f["roi"]))
    x = b9ext.vu26(e["eeg"].astype(np.float64) * 1e6, [str(k) for k in e["channels"]], 250.); np.savez(out / f"eeg26/{new}.npz", eeg=x.astype(np.float32), trig=np.asarray(e["trig"], float)[:n], sfreq=250., channels=np.array(b9ext.VU26)); np.savez(out / f"fmri/{new}.npz", roi=f["roi"], roi_names=f["roi_names"]); return new, n
if __name__ == "__main__":
    import multiprocessing as mp
    old_ev, out = Path(sys.argv[1]) / "bridge009", Path(sys.argv[2]); old = sorted(p.stem for p in (old_ev / "nat/cache3").glob("*.npz")); people = sorted({o.split("-")[0] for o in old}); names = {}
    for p in people: names |= {f"sub{int(p[3:]):02d}-scan{k:02d}": o for k, o in enumerate((o for o in old if o.split("-")[0] == p), 1)}
    assert len(names) == 158 and len(people) == 22, (len(names), len(people))
    for d in ("ev/bridge009/ds003768/cache3", "ev/bridge009/heart/rest", "small/bridge009/heart/rest", "eeg26", "fmri", "folds"): (out / d).mkdir(parents=True, exist_ok=True)
    for n, o in names.items():
        for src, dst in ((old_ev / f"nat/cache3/{o}.npz", out / f"ev/bridge009/ds003768/cache3/{n}.npz"), (old_ev / f"heart/nat/{o}.npz", out / f"ev/bridge009/heart/rest/{n}.npz")):
            if not dst.exists(): dst.symlink_to(src.resolve())
        q = out / f"small/bridge009/heart/rest/{n}.npz"; q.write_bytes((old_ev / f"heart/nat/{o}.npz").read_bytes())
    S = [f"sub{int(p[3:]):02d}" for p in people]; pick = lambda who: [n for n in sorted(names) if n.split("-")[0] in who]; folds = []
    for k in range(8):
        te = [s for i, s in enumerate(S) if i % 8 == k]; rest = [s for s in S if s not in te]; va = [s for j, s in enumerate(rest) if j % 6 == 2]
        folds.append(dict(name=f"nat_{k:02d}", test=pick(te), val=pick(va), test_people=te, val_people=va)); tr = [s for s in rest if s not in va]; json.dump(dict(train=pick(tr), val=pick(va), test=pick(te)), open(out / f"folds/split_nat_{k:02d}.json", "w")); print(k, "test", te, "stop", va, "train", len(tr))
    json.dump(dict(runs=sorted(names), folds=folds, excluded=[]), open(out / "folds/c3_folds.json", "w")); json.dump(names, open(out / "names.json", "w"), indent=0)
    json.dump({f"nat|{f['name']}": json.load(open(out / f"folds/split_{f['name']}.json")) for f in folds}, open(out / "folds/splits.json", "w"))
    with mp.get_context("spawn").Pool(int(sys.argv[3])) as pool: print("runs", len(pool.map(one, [(n, o, out) for n, o in names.items()], chunksize=4)))
    print("PREPARED")
