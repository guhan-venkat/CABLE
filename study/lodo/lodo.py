"""Whole data sets left out: the same inputs for a linear estimator and for networks.

    python lodo.py prep OUT SET [inputs]                 one data set (nb rest odd dg ucl nat): inputs of every run once, second moments per person
    python lodo.py run  OUT PROCS SETS [designs] [cells] SETS joined by +; designs lodo,cv8 (default both); cells as input:readout
    python lodo.py check OUT SET                         inputs made here against cablea.design on one split

designs  lodo  every data set left out once: trained on all people of the other sets            (a new data set)
         cv8   eight folds of people, every data set in every fold: trained on the other people  (new people of familiar sets)
         nN.D  the folds of cv8 with N training people only (part H4): draw D of a random order of the fold's people, nested over N; one person in six more, from the end of the order, stops the networks
inputs   maps  CABLE's first member        fine  the same without its alignment steps (member 9)
readouts est   CABLE's linear estimator (own deviation for every training person)      ridge  the same with one weight set
         sgd   linear map learned by gradient descent          mlp  one hidden layer of 256 units; both averages of five trainings, stopped on validation people of the training sets
         mlps  the hidden-layer network with its stopping time chosen for new data sets: every training set left out in turn gives a number of epochs, then trained on all training people for the median of them
Validation people: every sixth person of every training set. Only sgd and mlp need them; every readout is fitted on the remaining training people, so all see the same people.
Lags are in steps of 0.8 s before the start of the volume, so sets with different TR can be mixed. No alertness term. Every scan: volumes 12 to the end, targets standardised inside the scan.
Writes OUT/pred/{design}/{input}_{readout}/{split}.npz (scan -> volumes x 7). Prints no score."""
import json, os, sys, time; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model14"), os.environ.get("SWAP", "/data/code/swap")]
from cablea import *
import swap
MAPS = dict(maps="m01", fine="m09"); RO = ("est", "ridge", "sgd", "mlp", "mlps")

def prep(out, d, inputs):
    for inp in inputs:
        cfg = MEM[MAPS[inp]]; p = Path(out) / "in" / inp / d; p.mkdir(parents=True, exist_ok=True); runs = source(d, cfg["fams"]); per = {}
        for r in runs:
            f = b9lib.featurize(r, cfg); v = r["valid"]; vol, row = vols(r); np.save(p / f"{r['run']}.npy", f.astype(np.float32)); x = f[v]; q = per.setdefault(r["sub"], [0, 0, 0]); q[0] += len(x); q[1] = q[1] + x.sum(0); q[2] = q[2] + x.T @ x
            np.savez(p / f"{r['run']}.meta.npz", sub=r["sub"], vol=vol, row=row, Y=zs(r["Ynb"][vol].astype(np.float64)).astype(np.float32), alert=alertness(r))
        for q, (n, m, c) in per.items(): np.savez(p / f"{q}.mom.npz", n=n, m=m, c=c.astype(np.float32) if n else c)
        print("PREP", inp, d, len(runs), "runs", len(per), "people", flush=True)

class Inputs:
    def __init__(s, out, inp, sets):
        s.p = Path(out) / "in" / inp; s.runs = [(d, f.name[:-9]) for d in sets for f in sorted((s.p / d).glob("*.meta.npz"))]; s.M = [dict(np.load(s.p / d / f"{n}.meta.npz")) for d, n in s.runs]; s.set = [d for d, _ in s.runs]
        s.sub = [f"{d}:{m['sub']}" for (d, _), m in zip(s.runs, s.M)]; s.name = [f"{d}:{n}" for d, n in s.runs]; s.Y = [m["Y"].astype(np.float64) for m in s.M]; s.Bl = lag_basis()
    def design(s, tr, use):
        """as cablea.design: components and their scale from the training people"""
        N = 0; m = 0; C = 0
        for q in sorted({s.sub[i] for i in tr}): d, u = q.split(":"); z = np.load(s.p / d / f"{u}.mom.npz"); N += int(z["n"]); m = m + z["m"]; C = C + z["c"].astype(np.float64)
        mu = m / N; C -= N * np.outer(mu, mu); lam_, V = eigsh(C, k=CFG["K"], which="LA", v0=np.ones(len(mu)), tol=1e-7); o = np.argsort(-lam_); lam_, V = lam_[o] / N, V[:, o]
        return {i: lagged(prior_z((np.load(s.p / s.set[i] / f"{s.runs[i][1]}.npy").astype(np.float64) - mu) @ V, lam_), lam_, s.M[i]["row"], s.Bl) for i in use}

def splits(I, design):
    P = sorted(set(I.sub)); D = {q: q.split(":")[0] for q in P}; k = {q: [p for p in P if D[p] == D[q]].index(q) for q in P}; out = {}
    if design == "lodo": T = {d: {q for q in P if D[q] == d} for d in dict.fromkeys(D.values())}
    else: T = {f"cv{j}": {q for q in P if k[q] % 8 == j} for j in range(8)}
    for name, te in T.items():
        rest = [q for q in P if q not in te]; va = {q for d in set(D.values()) for j, q in enumerate([p for p in rest if D[p] == d]) if j % 6 == 2}; tr = set(rest) - va
        if design[0] == "n": N, draw = (int(v) for v in design[1:].split(".")); o = [rest[j] for j in np.random.default_rng([draw, int(name[2:])]).permutation(len(rest))]; tr, va = set(o[:N]), set(o[-max(1, int(np.ceil(N / 6))):])
        ix = lambda A: [i for i, q in enumerate(I.sub) if q in A]
        assert not (tr & te or va & te or tr & va); out[name] = ix(tr), ix(va), ix(te)
    return out

def train(X, Y, tr, va, te, epochs=None, seeds=(1, 2, 3, 4, 5)):
    """the hidden-layer network of swap.py for a fixed number of epochs (epochs given) or up to the best epoch on the scans va"""
    import torch, torch.nn as nn; torch.set_num_threads(1); H = swap.NET; A = np.concatenate([X[i] for i in tr]); mu = A.mean(0); sd = np.sqrt(A.var(0).mean()) + 1e-12; f = lambda i: torch.tensor((X[i] - mu) / sd, dtype=torch.float32)
    Xt = torch.cat([f(i) for i in tr]); Yt = torch.tensor(np.concatenate([Y[i] for i in tr]), dtype=torch.float32); out, at = [], []; V = [f(i) for i in va]; T = {i: f(i) for i in te}; del A
    for seed in seeds:
        torch.manual_seed(seed); net = nn.Sequential(nn.Linear(Xt.shape[1], H["hid"]), nn.GELU(), nn.Dropout(H["drop"]), nn.Linear(H["hid"], 7)); opt = torch.optim.AdamW(net.parameters(), lr=H["lr"], weight_decay=H["wd"]); best, bad, ep_at = -9, 0, 0
        for ep in range(epochs or H["epochs"]):
            net.train(); o = torch.randperm(len(Xt))
            for k in range(0, len(Xt), H["bs"]): j = o[k:k + H["bs"]]; loss = ((net(Xt[j]) - Yt[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            if epochs: continue
            net.eval()
            with torch.no_grad(): v = float(np.mean([corr(net(x).numpy().astype(float), Y[i]).mean() for x, i in zip(V, va)]))
            if v > best: best, bad, ep_at = v, 0, ep
            else:
                bad += 1
                if bad >= H["patience"]: break
        net.eval(); at.append(ep_at + 1)
        if epochs:
            with torch.no_grad(): out.append({i: net(T[i]).numpy() for i in te})
    return at if epochs is None else {i: np.mean([o[i] for o in out], 0) for i in te}

def job(a):
    out, sets, design, sp, inp, ros = a; t0 = time.time(); I = Inputs(out, inp, sets); tr, va, te = splits(I, design)[sp]; f = lambda r: Path(out) / "pred" / design / f"{inp}_{r}" / f"{sp}.npz"; ros = [r for r in ros if not f(r).exists()]
    if not ros: return design, sp, inp, 0
    X = I.design(tr, tr + va + te)
    for r in ros:
        if r in ("est", "ridge"): P, info = swap.linear(X, I.Y, I.sub, tr, te, swap.LAMS[inp], .3 if r == "est" else 0.)
        elif r in ("sgd", "mlp"): P, info = swap.network(X, I.Y, tr, va, te, r == "mlp", False)
        else:
            E = {}
            for d in sorted({I.set[i] for i in tr}): E[d] = int(np.median(train(X, I.Y, [i for i in tr if I.set[i] != d], [i for i in tr if I.set[i] == d], [], seeds=(1, 2, 3))))
            n = int(np.median(list(E.values()))); P, info = train(X, I.Y, tr, [], te, epochs=max(1, n)), dict(epochs=n, per_set=E)
        p = f(r); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz"); np.savez(tmp, **{I.name[i]: np.asarray(x, np.float32) for i, x in P.items()}); os.replace(tmp, p)
        p.with_suffix(".json").write_text(json.dumps(dict(info, trained_on=len({I.sub[i] for i in tr}), stopped_on=len({I.sub[i] for i in va}), tested_on=len({I.sub[i] for i in te}))))
    return design, sp, inp, round(time.time() - t0)

if __name__ == "__main__":
    import multiprocessing as mp
    what, out = sys.argv[1:3]
    if what == "prep": prep(out, sys.argv[3], sys.argv[4].split(",") if len(sys.argv) > 4 else ["maps", "fine"])
    elif what == "check":                                                    # one split of nb: this file's inputs against cablea.design
        runs = runs_of("nb_held", MEM["m01"]["fams"]); tr, te = splits_of("nb_held", runs, "to")["held5"]; F = [b9lib.featurize(r, MEM["m01"]) for r in runs]; n = [int(r["valid"].sum()) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]
        G, _ = design(F, runs, n, mm, [alertness(r) for r in runs], [vols(r) for r in runs], tr, te, lag_basis()); I = Inputs(out, "maps", ["nb"]); at = {q.split(":")[1]: k for k, q in enumerate(I.name)}; X = I.design([at[runs[i]["run"]] for i in tr], [at[runs[i]["run"]] for i in te])
        print("CHECK", len(te), "scans, smallest r between columns", min(float(np.min(np.abs(corr(G[i], X[at[runs[i]["run"]]])))) for i in te), "largest relative difference", max(float(np.abs(np.abs(G[i]) - np.abs(X[at[runs[i]["run"]]])).max() / np.abs(G[i]).max()) for i in te))
    else:
        procs, sets = int(sys.argv[3]), sys.argv[4].split("+"); designs = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] != "all" else ["lodo", "cv8"]; cells = sys.argv[6].split(",") if len(sys.argv) > 6 and sys.argv[6] != "all" else [f"{i}:{r}" for i in MAPS for r in RO]; t = time.time(); J = []
        for dsg in designs:
            for inp in dict.fromkeys(c.split(":")[0] for c in cells):
                ros = [c.split(":")[1] for c in cells if c.startswith(inp + ":")]; S = splits(Inputs(out, inp, sets), dsg); J += [(out, sets, dsg, sp, inp, ros) for sp in S]; print(dsg, inp, {k: tuple(len(v) for v in x) for k, x in S.items()}, ros, flush=True)
        with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
            for x in pool.imap_unordered(job, J): print(x, f"{time.time()-t:.0f}s", flush=True)
        print("LODO_DONE", flush=True)
