"""CABLE (lib/cablea.py, the unchanged population model) on the checkerboard EEG of people it has never seen.   See PROTOCOL_outside.md.

    python out_model.py fit    ARM OUT PROCS [folds|all] [members|all]     member_job and combine of cablea.py; seven signals
    python out_model.py smooth ARM OUT PROCS [folds|all] [members|all]     the same model written as weights on the training fMRI, for all 64 regions and for the shuffled-training null
ARM: rest  no checkerboard run in training (main)       all  with the other people's checkerboard runs
Environment: NOISE=1 replaces all fMRI by smooth noise (tests before the lock), with QUICK=1 on two settings.

22 people, 6 folds (sorted, every sixth); nothing at all of a left-out person is in training. The recordings to predict carry NaN in place of fMRI (out_feat.py), so no truth can reach the model.
Versions of every recording to predict (kinds out, off, on):   plain   {name}
  .n  12, 24, 36 and 48 Hz notched out of the EEG before the features
  .f  every band that touches 9 to 15 Hz filled with its mean over the recording (power: 9-11, 11-13, 13-15 Hz; covariance: 8-10, 10-13, 13-20 Hz), alertness included
Two changes for memory only: features are kept as 32-bit numbers, and featurised recordings are kept on disk and mapped into memory."""
import json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; os.environ.setdefault("EVIDENCE", "/data/outside"); sys.dont_write_bytecode = True
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "3")
sys.path[:0] = [str(HERE), str(HERE / "lib")]
import numpy as np
import cablea
from cablea import MEM, ALL, FIRST, CFG, zs, vols, lag_basis, alertness, design
NAT, OUT0, NFOLD = Path("/data/nat/cache3"), Path("/data/outside"), 6; NOISE = bool(os.environ.get("NOISE")); FDIR = OUT0 / "F"
used = lambda: json.loads((HERE / "runs_used.json").read_text())["runs"]
def fill(k, x):
    """bands that touch 9 to 15 Hz replaced by their mean over the usable bins of the recording"""
    x = x.astype(np.float32).copy(); ok = np.isfinite(x).all(1); m = x[ok].mean(0)
    if "cc7" in k: s = x.reshape(len(x), 351, 7); b = [2, 3, 4]; s[:, :, b] = m.reshape(351, 7)[None][:, :, b]
    else: nb = x.shape[1] // 26; assert nb in (22, 44) and x.shape[1] == 26 * nb, (k, x.shape); s = x.reshape(len(x), 26, nb); b = [4, 5, 6] if nb == 22 else [8, 9, 10, 11, 12, 13]; s[:, :, b] = m.reshape(26, nb)[None][:, :, b]
    x[~ok] = np.nan; return x
class Run(dict):
    """feature families are read when they are asked for and not kept"""
    def __missing__(self, k):
        with np.load(self["file"]) as z: x = z["v26_" + ("cf2" if k == "abs" else k)]
        return fill("cf2" if k == "abs" else k, x) if self["v"] == "f" else x
def train_runs(arm):
    out = []
    for k, n in enumerate(sorted(used())):
        if arm == "rest" and n.endswith("-checker"): continue
        f = NAT / f"{n}.npz"; z = np.load(f); Y = z["Ynb"]
        if NOISE: import scoring; y, names = scoring.fmri(n); Y = np.r_[np.zeros((FIRST, 7)), y[:, scoring.seven(names)]]      # the same noise that null.py and out_score.py use
        out.append(Run(run=n, sub=n.split("-scan")[0], valid=z["valid"], Ynb=Y, Yraw=None, tr=2.1, set="nat", file=str(f), v="", train=True))
    return out
def test_recs():
    out = []
    for v, d in (("", "cache3"), ("n", "cache3n"), ("f", "cache3")):
        for f in sorted((OUT0 / d).glob("nat*.npz")):
            if ".part" in f.name: continue
            z = np.load(f); assert np.isnan(z["Ynb"]).all(), f; out.append(Run(run=f.stem + (f".{v}" if v else ""), sub=f.stem.split("-scan")[0], valid=z["valid"], Ynb=z["Ynb"], Yraw=None, tr=2.1, set="nat", file=str(f), v=v, train=False))
    return [r for r in out if r["valid"].mean() >= .5]                                                    # EEG rule of the two-day protocol
def runs_of(set_, fams): return train_runs(set_) + test_recs()
def splits_of(set_, runs, val):
    P = sorted({r["sub"] for r in runs}); assert len(P) == 22, len(P); S = {}
    for k in range(NFOLD):
        T = set(P[k::NFOLD]); S[f"f{k}"] = ([i for i, r in enumerate(runs) if r["train"] and r["sub"] not in T], [i for i, r in enumerate(runs) if not r["train"] and r["sub"] in T]); a, b = S[f"f{k}"]; assert a and b and not {runs[i]["sub"] for i in a} & {runs[i]["sub"] for i in b}
    return S
_featurize = cablea.b9lib.featurize
def featurize(r, cfg):
    m = next(k for k, c in MEM.items() if c is cfg); p = FDIR / m / f"{r['run']}.npy"
    if not p.exists(): p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(f".{os.getpid()}.npy"); np.save(t, _featurize(r, cfg).astype(np.float32)); os.replace(t, p)
    return np.load(p, mmap_mode="r")
def patch():
    cablea.runs_of, cablea.splits_of, cablea.b9lib.featurize = runs_of, splits_of, featurize
    if NOISE and os.environ.get("QUICK"): cablea.GRID[:] = [dict(g=0., lam=3e3), dict(g=.3, lam=3e3)]      # two settings instead of sixteen, for the test on noise only
def member(a): patch(); return cablea.member_job(a)
def merge(a): patch(); return cablea.combine(a)
def smooth(a):
    """One fold, all members, the setting that combine() picked: H so that the average prediction of a recording = H @ (training fMRI, every run standardised over volumes 12 on). Same mathematics as cablea.member_job:
    own deviation of every training person integrated out, A = rho X'X + lam I for each, w = (I + sum X'A^-1 X)^-1 sum A^-1 X'y"""
    arm, sp, out, ms = a; p = Path(out) / f"H_{sp}.npz"; t0 = time.time()
    if p.exists(): return sp, 0
    patch(); pk = json.loads(str(np.load(Path(out) / f"{sp}.npz")["picked"])); g, lam = pk["g"], pk["lam"]; Bl = lag_basis(); H = None; meta = None
    for m in ms:
        cfg = MEM[m]; runs = runs_of(arm, cfg["fams"]); tr, te = splits_of(arm, runs, "tv")[sp]; te = [i for i in te if runs[i]["v"] != "f"]; use = tr + te; F = {i: featurize(runs[i], cfg) for i in use}; n = {i: int(runs[i]["valid"].sum()) for i in use}; mm = {i: F[i][runs[i]["valid"]].sum(0) for i in use}
        A = {i: alertness(runs[i]) for i in use}; VR = {i: vols(runs[i]) for i in use}; G, st = design(F, runs, n, mm, A, VR, tr, te, Bl); Xt = lambda i: np.c_[G[i], np.sqrt(g) * st[i] * G[i]] if g else G[i]; D = Xt(tr[0]).shape[1]
        pers = sorted({runs[i]["sub"] for i in tr}); order = [i for q in pers for i in tr if runs[i]["sub"] == q]; At, B = np.eye(D), []
        for q in pers:
            X = np.concatenate([(lambda x: x - x.mean(0))(Xt(i)) for i in order if runs[i]["sub"] == q]); XX = X.T @ X; c = cablea.cho_factor(CFG["rho"] * XX + lam * np.eye(D), lower=True, check_finite=False); At += cablea.cho_solve(c, XX, check_finite=False); B.append(cablea.cho_solve(c, X.T, check_finite=False).astype(np.float32))
        c = cablea.cho_factor((At + At.T) / 2, lower=True, check_finite=False); S = cablea.cho_solve(c, np.concatenate([Xt(i) for i in te]).T, check_finite=False).T.astype(np.float32); B = np.concatenate(B, 1); H = np.zeros((len(S), B.shape[1]), np.float32) if H is None else H
        for k in range(0, len(S), 500): H[k:k + 500] += S[k:k + 500] @ B / len(ms)
        info = ([runs[i]["run"] for i in te], [runs[i]["run"] for i in order], [len(VR[i][0]) for i in order]); assert meta in (None, info); meta = info
    t = p.with_suffix(".part.npz"); np.savez(t, H=H, test=np.array(meta[0]), train=np.array(meta[1]), n_train=np.array(meta[2]), picked=json.dumps(pk)); os.replace(t, p); return sp, round(time.time() - t0)
if __name__ == "__main__":
    import multiprocessing as mp
    patch(); what, arm, out, procs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); assert arm in ("rest", "all"); pick = lambda k: None if len(sys.argv) <= k or sys.argv[k] == "all" else sys.argv[k].split(","); only, ms = pick(5), pick(6) or ALL; t = time.time()
    R = runs_of(arm, []); sps = [s for s in splits_of(arm, R, "tv") if not only or s in only]; Y = {r["run"]: zs(r["Ynb"][FIRST:].astype(np.float64)) for r in R if r["train"]}; T = [r for r in R if not r["train"]]; print(what, arm, "training runs", len(Y), "recordings to predict", {k: sum(r["run"].split("-")[-1] == k for r in T) for k in sorted({r["run"].split("-")[-1] for r in T})}, len(sps), "folds", len(ms), "members, noise" if NOISE else "members", flush=True); del R, T
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        if what == "fit":
            for x in pool.imap_unordered(member, [(arm, "tv", m, only, out) for m in ms]): print(x, round(time.time() - t), flush=True)
            for x in pool.imap_unordered(merge, [(arm, "tv", s, ms, out, Y) for s in sps]): print("picked", *x[:3], flush=True)      # the inner scores of the training people are saved, not printed
        else:
            for x in pool.imap_unordered(smooth, [(arm, s, out, ms) for s in sps]): print(x, round(time.time() - t), flush=True)
    print("DONE", what, arm, round(time.time() - t), "s", flush=True)
