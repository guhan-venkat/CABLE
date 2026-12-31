"""Weights of cable.py from several data sets that need not lie on one machine. Only sums travel, never a recording.

    python pool.py cov  OUTDIR SET+SET PROCS             on every machine: sums and products of the features, one file per member
    python pool.py pca  OUTDIR COVDIR [COVDIR ...]       once: components of all people together
    python pool.py sums OUTDIR SET+SET PROCS PCADIR      on every machine: what a person adds to the normal equations, for every penalty
    python pool.py solve OUT.npz PCADIR LAMBDA H SUMSDIR [SUMSDIR ...]      once: the weights. H: 0 without the heart, else its strength (all sets need heartbeats then)

Weights do not move with alertness (g = 0), the version for new sites. Same model, features and constants as ../model/cablea.py."""
import os, sys
sys.path[:0] = [os.environ.get("MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../model"))]
from cablea import *
import heart
SIGNALS = ["cuneus", "Heschl's gyrus", "middle frontal gyrus", "precuneus", "putamen", "thalamus", "global signal"]; LAM = [1e3, 3e3, 1e4, 3e4]; HS = [0., 30., 100.]
def data(sets, cfg):
    for d in sets.split("+"):
        for r in source(d, cfg["fams"]): r["sub"] = f"{d}:{r['sub']}"; yield r
def cov(a):
    m, sets, out = a; N, s, S = 0, 0., 0.
    for r in data(sets, MEM[m]): x = b9lib.featurize(r, MEM[m])[r["valid"]]; N += len(x); s = s + x.sum(0); S = S + x.T @ x
    np.savez(Path(out) / f"{m}.npz", N=N, s=s, S=S); return m, N
def pca(out, dirs):
    for m in ALL:
        Z = [np.load(Path(d) / f"{m}.npz") for d in dirs]; N = sum(int(z["N"]) for z in Z); mu = sum(z["s"] for z in Z) / N; S = sum(z["S"] for z in Z) - N * np.outer(mu, mu); lam, V = eigsh(S, k=CFG["K"], which="LA", v0=np.ones(len(mu)), tol=1e-7); o = np.argsort(-lam); np.savez(Path(out) / f"{m}.npz", mu=mu, V=V[:, o], lam=lam[o] / N); print(m, N, flush=True)
def sums(a):
    m, sets, out, pc = a; p = np.load(Path(pc) / f"{m}.npz"); hv = json.loads((Path(pc) / "heart.json").read_text())["var"] if (Path(pc) / "heart.json").exists() else None; Bl = lag_basis(); by, scans = {}, 0
    for r in data(sets, MEM[m]):
        VR = vols(r); G = lagged(prior_z((b9lib.featurize(r, MEM[m]) - p["mu"]) @ p["V"], p["lam"]), p["lam"], VR[1], Bl); X = np.c_[G, lagged(heart.causal(heart.rows(r)[:, [0, 1]], np.array(hv)), np.ones(2), VR[1], Bl)] if hv is not None and r["set"] != "dg" else G
        X = X - X.mean(0); y = zs(r["Ynb"][VR[0]].astype(np.float64)); S, b = by.get(r["sub"], (0., 0.)); by[r["sub"]] = S + X.T @ X, b + X.T @ y; scans += 1
    O = {}
    for j, l in enumerate(LAM):
        for h in HS:
            n = 800 + (40 if h else 0); A, B = 0., 0.
            if h and next(iter(by.values()))[0].shape[0] < n: continue
            d = np.r_[np.ones(800), np.full(n - 800, np.sqrt(h))]
            for S, b in by.values(): S, b = S[:n, :n] * d[:, None] * d, b[:n] * d[:, None]; f = cho_factor(l * np.eye(n) + CFG["rho"] * S); A = A + cho_solve(f, S); B = B + cho_solve(f, b)
            O[f"A|{l:g}|{h:g}"], O[f"b|{l:g}|{h:g}"] = A, B
    np.savez(Path(out) / f"{m}.npz", people=len(by), scans=scans, **O); return m, len(by), scans
def hearts(sets): v = [heart.rows(r)[:, [0, 1]].var(0) for r in data(sets, dict(fams=["cf2"])) if r["set"] != "dg"]; return dict(sum=np.sum(v, 0).tolist(), n=len(v))
if __name__ == "__main__":
    import multiprocessing as mp
    how, out = sys.argv[1:3]; ctx = mp.get_context("spawn")
    if how != "solve": Path(out).mkdir(parents=True, exist_ok=True)
    if how == "cov":
        sets, n = sys.argv[3], int(sys.argv[4]); (Path(out) / "heart.json").write_text(json.dumps(hearts(sets)))
        with ctx.Pool(n, maxtasksperchild=1) as p:
            for x in p.imap_unordered(cov, [(m, sets, out) for m in ALL]): print(*x, flush=True)
    elif how == "pca":
        pca(out, sys.argv[3:]); J = [json.loads((Path(d) / "heart.json").read_text()) for d in sys.argv[3:]]; n = sum(j["n"] for j in J); (Path(out) / "heart.json").write_text(json.dumps(dict(var=(sum(np.array(j["sum"]) for j in J) / n).tolist(), scans=n)))
    elif how == "sums":
        with ctx.Pool(int(sys.argv[4]), maxtasksperchild=1) as p:
            for x in p.imap_unordered(sums, [(m, sys.argv[3], out, sys.argv[5]) for m in ALL]): print(*x, flush=True)
    else:
        pc, l, h, dirs = Path(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6:]; Bl = lag_basis(); D = {}; wide = lambda v, k: np.einsum("lb,bks->lks", Bl, v.reshape(Bl.shape[1], k, -1))
        for m in ALL:
            Z = [np.load(Path(d) / f"{m}.npz") for d in dirs]; A, b = [sum(z[f"{c}|{l:g}|{h:g}"] for z in Z) for c in "Ab"]; w = np.linalg.solve(A + np.eye(len(A)), b); p = np.load(pc / f"{m}.npz"); D |= {f"{m}.mu": p["mu"], f"{m}.V": p["V"], f"{m}.lam": p["lam"], f"{m}.w": wide(w[:800], 40)[None]}
            if h: D[f"{m}.heart"] = np.sqrt(h) * wide(w[800:], 2)
        if h: D["heart.var"] = np.array(json.loads((pc / "heart.json").read_text())["var"])
        D |= dict(alertness=np.array([0., 1.]), people=np.array(sum(int(z["people"]) for z in Z)), scans=np.array(sum(int(z["scans"]) for z in Z))); np.savez_compressed(out, **{k: v.astype(np.float32) if k.endswith((".V", ".w", ".mu", ".heart")) else v for k, v in D.items()}, signals=np.array(SIGNALS)); print("wrote", out, round(os.path.getsize(out) / 1e6, 1), "MB;", int(D["people"]), "people,", int(D["scans"]), "scans")
