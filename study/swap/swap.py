"""Swap test on features: every input with every readout, same people for training, same people unseen.
    python swap.py SET OUTDIR PROCS [splits: all or a,b,c] [cells: all or maps:est,morlet:mlp,...]
SET      as in ../model/cablea.py: nb_dev17 (development), C1a, C3, C4 ...
inputs   morlet  Morlet energies of the MEL network, second version (16 s before the volume, 1,040 numbers; MORLET = folder of ../fair/simple.py cache)
         fine    CABLE's first member without its alignment steps (fine spectra + band covariances: the families of member 9)
         maps    CABLE's first member (aligned)
         fine and maps: 40 components of the training people, running scores, 30 lags of 0.8 s
readouts ridge   linear, one weight set for all people
         est     CABLE's estimator: the same with an own deviation for every training person (rho = .3)
         sgd     the same linear map learned by gradient descent, stopped on the validation people
         mlp     one hidden layer of 256 units, stopped on the validation people (the recipe of the MEL network)
         sgd and mlp are averages of five trainings
Everybody is fitted on the training people only (val people: early stopping of sgd and mlp, nothing for ridge and est, whose penalty is chosen by leaving training people out).
No alertness term anywhere. maps:est is therefore the first member of the new CABLE without alertness, fitted on training people; CHECK=DIR compares it with that output of cablea.py.
Writes OUTDIR/{input}_{readout}/{split}.npz: scan -> volumes 12 to the end x 7. Prints no score."""
import json, os, sys, time; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model14")]
from cablea import *
MOR = Path(os.environ.get("MORLET", "/data/bench/morlet")); MAPS = dict(maps="m01", fine="m09"); LAMS = dict(maps=[1e3, 3e3, 1e4, 3e4], fine=[1e3, 3e3, 1e4, 3e4], morlet=[1e3, 3e3, 1e4, 3e4, 1e5, 3e5]); NET = dict(hid=256, drop=.2, lr=1e-3, wd=1e-4, bs=256, epochs=200, patience=20)
CELLS = [f"{i}:{r}" for i in ("morlet", "fine", "maps") for r in ("ridge", "est", "sgd", "mlp")]
def linear(X, Y, subs, tr, te, lams, rho):
    """the estimator of cablea.py for any inputs; penalty from leaving out one training person at a time, one penalty for all signals"""
    pers = sorted({subs[i] for i in tr}); W, best = {}, (-9, None)
    for q in pers:
        ii = [i for i in tr if subs[i] == q]; Xp = np.concatenate([X[i] - X[i].mean(0) for i in ii]); Yp = np.concatenate([Y[i] for i in ii])
        if len(Xp) <= Xp.shape[1]: e, U = eigh(Xp @ Xp.T, check_finite=False); e = np.maximum(e, 0); W[q] = (e, U.T @ Xp, U.T @ Yp)
        else: e, U = eigh(Xp.T @ Xp, check_finite=False); e = np.maximum(e, 1e-9); s = np.sqrt(e); W[q] = (e, s[:, None] * U.T, (U.T @ (Xp.T @ Yp)) / s[:, None])
    for lam in lams:
        N, b = {}, {}
        for q in pers: e, M, Uy = W[q]; d = 1 / (rho * e + lam); N[q] = M * np.sqrt(d)[:, None]; b[q] = M.T @ (d[:, None] * Uy)
        A, v = sum(x.T @ x for x in N.values()), sum(b.values()); I = np.arange(len(A))
        def solve(S, u): S = S.copy(); S[I, I] += 1; return cho_solve(cho_factor(S, lower=True, overwrite_a=True, check_finite=False), u, check_finite=False)
        sc = []
        for q in pers: w = solve(A - N[q].T @ N[q], v - b[q]); sc.append(np.mean([corr(X[i] @ w, Y[i]).mean() for i in tr if subs[i] == q]))
        if np.mean(sc) > best[0]: best = (np.mean(sc), lam, solve(A, v))
    return {i: (X[i] @ best[2]).astype(np.float32) for i in te}, dict(lam=best[1], inner=round(float(best[0]), 4))
def network(X, Y, tr, va, te, hidden, unit):
    """b9mel.mel_fit_predict with or without its hidden layer. unit: every input to SD 1 (their recipe), or one scale for all inputs, which keeps the smoothness and the sizes of CABLE's inputs"""
    import torch, torch.nn as nn; torch.set_num_threads(1); A = np.concatenate([X[i] for i in tr]); mu = A.mean(0); sd = A.std(0) + 1e-6 if unit else np.full(A.shape[1], np.sqrt((A.var(0)).mean()) + 1e-12); f = lambda i: torch.tensor((X[i] - mu) / sd, dtype=torch.float32)
    Xt = torch.cat([f(i) for i in tr]); Yt = torch.tensor(np.concatenate([Y[i] for i in tr]), dtype=torch.float32); V, T, out, ep_ = [f(i) for i in va], {i: f(i) for i in te}, [], []
    for seed in (1, 2, 3, 4, 5):
        torch.manual_seed(seed); p = Xt.shape[1]; net = nn.Sequential(nn.Linear(p, NET["hid"]), nn.GELU(), nn.Dropout(NET["drop"]), nn.Linear(NET["hid"], 7)) if hidden else nn.Linear(p, 7)
        if not hidden: nn.init.zeros_(net.weight); nn.init.zeros_(net.bias)
        opt = torch.optim.AdamW(net.parameters(), lr=NET["lr"] if hidden else NET["lr"] / 3, weight_decay=NET["wd"]); best, bad, keep = -9, 0, None
        for ep in range(NET["epochs"]):
            net.train(); o = torch.randperm(len(Xt))
            for k in range(0, len(Xt), NET["bs"]): j = o[k:k + NET["bs"]]; loss = ((net(Xt[j]) - Yt[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad(): v = float(np.mean([corr(net(x).numpy().astype(float), Y[i]).mean() for x, i in zip(V, va)]))
            if v > best: best, bad, keep = v, 0, {k: t.detach().clone() for k, t in net.state_dict().items()}; at = ep
            else:
                bad += 1
                if bad >= NET["patience"]: break
        net.load_state_dict(keep); net.eval(); ep_.append(at)
        with torch.no_grad(): out.append({i: net(T[i]).numpy() for i in te})
    return {i: np.mean([o[i] for o in out], 0) for i in te}, dict(epochs=ep_)
def job(a):
    set_, inp, only, cells, out = a; todo = [c.split(":")[1] for c in cells if c.startswith(inp + ":")]; t0 = time.time(); fams = MEM[MAPS[inp]]["fams"] if inp in MAPS else ["cf2"]; runs = runs_of(set_, fams); names = [r["run"] for r in runs]; subs = [r["sub"] for r in runs]; VR = [vols(r) for r in runs]; Y = [zs(r["Ynb"][v].astype(float)) for r, (v, _) in zip(runs, VR)]
    if inp in MAPS: cfg = MEM[MAPS[inp]]; F = [b9lib.featurize(r, cfg) for r in runs]; n = [int(r["valid"].sum()) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]; A = [alertness(r) for r in runs]; Bl = lag_basis(); eye = np.eye(CFG["L"])
    else: sub = "nb" if set_[:2] in ("nb", "C1") else dict(C3="c3", C4="c4")[set_]; E = [np.nan_to_num(np.load(MOR / sub / f"{x}.npz")["g"].astype(float))[v] for x, (v, _) in zip(names, VR)]
    full, less = splits_of(set_, runs, "tv"), splits_of(set_, runs, "to")
    for sp in full:
        if only and sp not in only: continue
        tr, te = less[sp]; va = [i for i in full[sp][0] if i not in tr]; miss = [r for r in todo if not (Path(out) / f"{inp}_{r}" / f"{sp}.npz").exists()]
        if set_ == "nb_dev17": P = sorted({subs[i] for i in tr}); k = P[0:0] or [q for j, q in enumerate(P) if j % 4 == 0]; va = [i for i in tr if subs[i] in k]; tr = [i for i in tr if subs[i] not in k]      # development: four training people stop the networks, as in dev_fold of b9mel.py
        if not miss: continue
        assert va and not ({subs[i] for i in va} | {subs[i] for i in te}) & {subs[i] for i in tr}, sp
        if inp in MAPS: G, _ = design(F, runs, n, mm, A, VR, tr, te + va, Bl); X = G
        else: mu, sd = np.concatenate([E[i] for i in tr]).mean(0), np.concatenate([E[i] for i in tr]).std(0) + 1e-6; X = {i: (E[i] - mu) / sd for i in tr + te + va}
        for r in miss:
            P, info = linear(X, Y, subs, tr, te, LAMS[inp], .3 if r == "est" else 0.) if r in ("ridge", "est") else network(X, Y, tr, va, te, r.startswith("mlp"), inp == "morlet" or r.endswith("_unit"))
            p = Path(out) / f"{inp}_{r}" / f"{sp}.npz"; p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, **{names[i]: x for i, x in P.items()}); os.replace(tmp, p); p.with_suffix(".json").write_text(json.dumps(dict(info, trained_on=sorted({subs[i] for i in tr}), stopped_on=sorted({subs[i] for i in va}))))
    return inp, only, round(time.time() - t0)
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); only = None if len(sys.argv) < 5 or sys.argv[4] == "all" else sys.argv[4].split(","); cells = CELLS if len(sys.argv) < 6 or sys.argv[5] == "all" else sys.argv[5].split(","); inputs = list(dict.fromkeys(c.split(":")[0] for c in cells))
    if os.environ.get("CHECK"):                                              # maps:est against `cablea.py SET DIR PROCS all m01 to`
        d = []
        for p in sorted((Path(out) / "maps_est").glob("*.npz")):
            a, b = np.load(p), np.load(Path(os.environ["CHECK"]) / p.name); same = json.loads(str(b["picked_nostate"]))["lam"] == json.loads(p.with_suffix(".json").read_text())["lam"]; d += [(p.stem, same, float(np.abs(a[k] - b["nostate|" + k]).max())) for k in a.files]
        print("CHECK", len(d), "scans, same penalty in", sum(x[1] for x in d), "largest difference where it is the same", max([x[2] for x in d if x[1]], default=None)); sys.exit()
    runs = runs_of(set_, ["cf2"]); sps = [s for s in splits_of(set_, runs, "to") if not only or s in only]; del runs; k = max(1, procs // len(inputs)); print(set_, len(sps), "splits", cells, flush=True); t = time.time()
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(job, [(set_, i, c, cells, out) for c in [sps[j::k] for j in range(k)] if c for i in inputs]): print(x, flush=True)
    print(f"SWAP_DONE {set_} {time.time()-t:.0f}s")
