"""A3 of ADDENDUM_outside.md, search for the reason. Exploratory.
    python explore.py eog PROCS                 outside and scanner-off EEG with the eye channels regressed out of all 61 scalp channels -> features in /data/outside/cache3e and cache3v
    python explore.py pred EXPORTDIR OUT PROCS  predictions of all 66 signals for changed features, with the fitted models of export.py
Changed features: a group of bands filled with its mean over the recording (`-lo` below 7 Hz, `-mid` 7 to 15 Hz, `-hi` above 15 Hz) or everything except one group filled (`lo`, `mid`, `hi`); covariance bands 1-4 and 4-8 count as lo, 8-10 and 10-13 as mid,
the others as hi. `eog`: both eye channels regressed out; `veog`: only their difference (upper minus lower) regressed out."""
import json, os, sys, time, warnings
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "2")
warnings.filterwarnings("ignore"); sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
D = Path("/data/outside"); POWER = dict(lo=[0, 1, 2], mid=[3, 4, 5, 6], hi=list(range(7, 22))); COV = dict(lo=[0, 1], mid=[2, 3], hi=[4, 5, 6]); G3 = ("lo", "mid", "hi")
def filled(k, x, groups):
    x = x.astype(np.float32).copy(); ok = np.isfinite(x).all(1); m = x[ok].mean(0)
    if "cc7" in k: b = [i for g in groups for i in COV[g]]; s = x.reshape(len(x), 351, 7); s[:, :, b] = m.reshape(351, 7)[None][:, :, b]
    else: nb = x.shape[1] // 26; b = [i for g in groups for i in POWER[g]]; b = b if nb == 22 else [j for i in b for j in (2 * i, 2 * i + 1)]; s = x.reshape(len(x), 26, nb); s[:, :, b] = m.reshape(26, nb)[None][:, :, b]
    x[~ok] = np.nan; return x
def eog(a):
    r, off = a; import out_eeg as O, setio; from out_feat import NV, NB; import b9ext, b9feat2
    C, E = O.C, O.E; z = np.load(D / f"eeg/{r['rec']}.npz"); y = z["eeg"].astype(np.float64) * 1e6; x = E.Bits(setio.data(r["path"] + ".set")); s0 = r["s1"][0] - off; a0 = max(0, s0 - O.M); a0 += (s0 - a0) % O.Q; b0 = min(len(x), s0 + O.NV * O.TR + O.M); ch = [i for i, n in enumerate(r["names"]) if n.upper().startswith("EOG")]; assert len(ch) == 2, r["names"]
    e = []
    for c in ch: v = np.asarray(x[a0:b0, c]) * .5; v = v - C.box(C.box(v, O.TR), O.TR); e.append(C.oaconvolve(np.pad(v, 600, mode="edge"), C.LP, mode="valid")[::O.Q])
    m = (s0 - a0) // O.Q; e = O.mains(C.hp(np.array(e)))[:, m:m + y.shape[1]]; names = [str(c) for c in z["channels"]]; res = {}
    for d, w in (("cache3e", e), ("cache3v", e[1:] - e[:1])):                    # both channels as recorded (against FCz, so they carry brain signals of the reference too); then upper minus lower, which keeps blinks and vertical movements only
        B = np.linalg.lstsq(w.T, y.T, rcond=None)[0].T; q = y - B @ w; share = 1 - q.var(1) / y.var(1); f = {"v26_" + k: v.astype(np.float32) for k, v in b9feat2.frozen_families(b9ext.vu26(q, names, 250.), 250., NB).items()}; o = D / d / f"{r['rec']}.npz"; o.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f"{o}.part.npz", valid=np.isfinite(f["v26_cf2"]).all(1), Ynb=np.full((NV, 7), np.nan, np.float32), share=share, channels=np.array(names), **f); os.replace(f"{o}.part.npz", o); res[d] = {n: round(float(share[names.index(n)]), 2) for n in ("Fp1", "Fz", "Cz", "Pz", "Oz")}
    return json.dumps(dict(id=r["rec"], eye_channels=[r["names"][i] for i in ch], share_removed=res))
class R3(dict):
    def __missing__(self, k):
        with np.load(self["file"]) as z: x = z["v26_" + k]
        return filled(k, x, self["fill"]) if self["fill"] else x
def variants():
    V = {"plain": ("cache3", ()), **{"-" + g: ("cache3", (g,)) for g in G3}, **{g: ("cache3", tuple(q for q in G3 if q != g)) for g in G3}, "eog": ("cache3e", ()), "veog": ("cache3v", ())}; out = []
    for v, (d, g) in V.items():
        for f in sorted((D / d).glob("nat*.npz")):
            if ".part" not in f.name and S.truth_of(f.stem): z = np.load(f); out.append(R3(run=f"{f.stem}|{v}", sub=S.person(f.stem), valid=z["valid"], Ynb=z["Ynb"], tr=2.1, file=str(f), fill=g))
    return out
def pred(a):
    m, ex, out = a; import out_model as M, export as X; p = Path(out) / f"x_{m}.npz"; t0 = time.time()
    if p.exists(): return m, 0
    E = {k: v for k, v in np.load(Path(ex) / f"{m}.npz").items()}; P = {}
    for r in variants(): P[r["run"]] = X.apply(E, (int(r["sub"][3:]) - 1) % 6, r, M._featurize(r, M.MEM[m]).astype(np.float32)).astype(np.float32)
    Path(out).mkdir(parents=True, exist_ok=True); np.savez(p.with_suffix(".part.npz"), **P); os.replace(p.with_suffix(".part.npz"), p); return m, round(time.time() - t0)
if __name__ == "__main__":
    import multiprocessing as mp
    if sys.argv[1] == "eog":
        import recs; O = json.loads((D / "offsets.json").read_text()); J = [(r, O[r["person"]]) for r in recs.recs() if (D / f"eeg/{r['rec']}.npz").exists() and not (D / f"cache3v/{r['rec']}.npz").exists()]
        with mp.get_context("spawn").Pool(int(sys.argv[2]), maxtasksperchild=8) as pool: [print(f"{i}/{len(J)}", l, flush=True) for i, l in enumerate(pool.imap_unordered(eog, J), 1)]
    else:
        from out_model import ALL
        with mp.get_context("spawn").Pool(int(sys.argv[4]), maxtasksperchild=1) as pool: [print(x, flush=True) for x in pool.imap_unordered(pred, [(m, sys.argv[2], sys.argv[3]) for m in ALL])]
    print("DONE explore", sys.argv[1], flush=True)
