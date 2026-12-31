"""How much does the size of a network matter, and how much do its inputs? (PROTOCOL.md, Part O)
Fully connected networks of 0, 1, 2 or 4 hidden layers with 64 to 2,048 units, on two kinds of input, every one with the same small search.
    python sweep.py tune ARR OUT INPUTS ARCHS             16 settings (12 without a hidden layer), each of the 17 development people left out in turn, one training each -> OUT/tune/{input}_{arch}.json
    python sweep.py test ARR OUT INPUTS ARCHS SETS        best setting of tune, three trainings averaged -> OUT/{set}/{input}_{arch}/{split}.npz (scan -> volumes 12 to the end x 7)
ARR of sweep_export.py; INPUTS maps,morlet; ARCHS layers x units, like 0x0,1x64,4x2048; SETS C1a,C3,lodo (lodo: maps only).  env DEVICE, GB (memory for one batch of networks)
The recipe of swap.py's network: GELU and dropout after every hidden layer, AdamW, batches of 256, up to 200 epochs, stopped on the validation people (20 epochs without a better mean r).
From the second hidden layer on, the input of a layer is added to its output. Several settings (or trainings) of one split are trained side by side as one batch of networks; they do not touch each other."""
import json, os, sys, time; from pathlib import Path
import numpy as np, torch
DEV = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"); GPU = DEV.startswith("cuda"); torch.backends.cuda.matmul.allow_tf32 = True; BS, EPOCHS, PATIENCE, SEEDS = 256, 200, 20, (1, 2, 3)
GRID = [dict(lr=a, wd=b, drop=c) for a in (3e-5, 1e-4, 3e-4, 1e-3) for b in (1e-2, 1.) for c in (.2, .5)]; GRID0 = [dict(lr=a, wd=b, drop=0.) for a in (1e-4, 3e-4, 1e-3) for b in (1e-2, .1, 1., 10.)]
size = lambda p, d, w: (p + 1) * 7 if d == 0 else (p + 1) * w + (d - 1) * (w + 1) * w + (w + 1) * 7

class Nets:
    """len(cfg) networks of the same shape, every one with its own weights, learning rate, weight decay and dropout"""
    def __init__(s, p, d, w, cfg, seeds):
        k = [p] + [w] * d + [7]; s.d, s.t = d, 0; s.P = []
        for l in range(d + 1):
            W, b = torch.zeros(len(cfg), k[l], k[l + 1]), torch.zeros(len(cfg), 1, k[l + 1])
            for m, q in enumerate(seeds):
                if d: g = torch.Generator().manual_seed(1000 * q + l); a = k[l] ** -.5; W[m].uniform_(-a, a, generator=g); b[m].uniform_(-a, a, generator=g)      # torch's own start of a linear layer; the network without hidden layers starts at zero
            s.P += [W.to(DEV).requires_grad_(), b.to(DEV).requires_grad_()]
        s.lr, s.wd, s.drop = (torch.tensor([float(c[q]) for c in cfg], device=DEV)[:, None, None] for q in ("lr", "wd", "drop")); s.m, s.v, s.best = [torch.zeros_like(x) for x in s.P], [torch.zeros_like(x) for x in s.P], [x.detach().clone() for x in s.P]
    def forward(s, x, P, train=False):
        h = x
        for l in range(s.d):
            z = torch.nn.functional.gelu(torch.baddbmm(P[2 * l + 1], h, P[2 * l]))
            if train: z = z * (torch.rand_like(z) >= s.drop) / (1 - s.drop)
            h = z if l == 0 else h + z
        return torch.baddbmm(P[-1], h, P[-2])
    def step(s, x, y):
        with torch.autocast("cuda", torch.bfloat16, enabled=GPU): o = s.forward(x, s.P, True)
        g = torch.autograd.grad(((o.float() - y) ** 2).mean((1, 2)).sum(), s.P); s.t += 1; a, b = 1 - .9 ** s.t, (1 - .999 ** s.t) ** .5
        with torch.no_grad():
            for p, q, m, v in zip(s.P, g, s.m, s.v): p.mul_(1 - s.lr * s.wd); m.mul_(.9).add_(q, alpha=.1); v.mul_(.999).addcmul_(q, q, value=.001); p.sub_(m.div(v.sqrt().div_(b).add_(1e-8)).mul_(s.lr / a))      # AdamW as in torch
    @torch.no_grad()
    def predict(s, x, P):
        o = []
        for q in x.split(4096):
            with torch.autocast("cuda", torch.bfloat16, enabled=GPU): o.append(s.forward(q.expand(len(P[0]), -1, -1), P).float())
        return torch.cat(o, 1)
    def keep(s, i):
        s.P = [x.detach()[i].requires_grad_() for x in s.P]; s.m, s.v = [x[i] for x in s.m], [x[i] for x in s.v]; s.lr, s.wd, s.drop = s.lr[i], s.wd[i], s.drop[i]

def rmean(P, Y, run):
    """mean over scans and signals of the correlation inside each scan, for every network. P: networks x rows x 7"""
    k = int(run.max()) + 1; c = torch.bincount(run, minlength=k).float()[:, None]; S = lambda x: torch.zeros(len(x), k, 7, device=x.device).index_add_(1, run, x) / c; Y = Y[None]; p, y = P - S(P)[:, run], Y - S(Y)[:, run]; return (S(p * y) / (S(p * p) * S(y * y)).sqrt().clamp_min(1e-12)).mean((1, 2))

def fit(D, d, w, cfg, seeds):
    """trains the networks, returns the predictions for the tested rows by the best epoch of each, and that epoch"""
    X, Y, V, Yv, rv, T = D; net = Nets(X.shape[1], d, w, cfg, seeds); M = len(cfg); G = [torch.Generator().manual_seed(77 + q) for q in seeds]; torch.manual_seed(5); al = torch.arange(M, device=DEV); best, bad, at = torch.full((M,), -9., device=DEV), torch.zeros(M, device=DEV), torch.zeros(M, device=DEV)
    for ep in range(EPOCHS):
        o = torch.stack([torch.randperm(len(X), generator=G[int(m)]) for m in al.tolist()]).to(DEV)
        for k in range(0, len(X), BS): j = o[:, k:k + BS]; net.step(X[j], Y[j])
        r = rmean(net.predict(V, net.P), Yv, rv); up = r > best[al]; bad[al] = torch.where(up, 0., bad[al] + 1); best[al] = torch.maximum(best[al], r); at[al[up]] = ep
        for b, p in zip(net.best, net.P): b[al[up]] = p.detach()[up]
        go = bad[al] < PATIENCE
        if not go.any(): break
        if go.sum() <= .67 * len(go): net.keep(go); al = al[go]
    return net.predict(T, net.best).cpu().numpy(), at.int().tolist()

class Data:
    def __init__(s, arr): s.arr = Path(arr); s.mor = {}
    def __call__(s, set_, sp, inp):
        z = np.load(s.arr / set_ / f"{sp}.npz"); st, role, nm = z["start"], z["role"], [str(x) for x in z["names"]]; y = z["y"]
        if inp == "maps": x = z["x"].astype(np.float32)
        else:
            sub = "c3" if set_ == "C3" else "nb"
            if sub not in s.mor: q = np.load(s.arr / "morlet" / f"{sub}.npz"); s.mor[sub] = {k: q[k] for k in q.files}
            x = np.concatenate([s.mor[sub][n] for n in nm]).astype(np.float64); a = x[:st[(role == 0).sum()]]; x = ((x - a.mean(0)) / (a.std(0) + 1e-6)).astype(np.float32); assert len(x) == len(y), sp
        a, b = st[(role == 0).sum()], st[(role <= 1).sum()]; assert (np.diff(role) >= 0).all(); f = lambda v: torch.from_numpy(np.ascontiguousarray(v)).to(DEV); run = np.repeat(np.arange((role == 1).sum()), np.diff(st)[role == 1]); te = [i for i in range(len(nm)) if role[i] == 2]
        return (f(x[:a]), f(y[:a]), f(x[a:b]), f(y[a:b]), f(run), f(x[b:])), [(nm[i], str(z["sub"][i]), slice(st[i] - b, st[i + 1] - b)) for i in te], y[b:]
def batches(d, w, p, cfg, seeds): k = max(1, int(float(os.environ.get("GB", 2.)) * 1e9 / (20 * size(p, d, w)))); return [(cfg[i:i + k], seeds[i:i + k]) for i in range(0, len(cfg), k)]
cor = lambda a, b: float(np.mean([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(7)]))
def names(arr, set_): return sorted(p.stem for p in (Path(arr) / set_).glob("*.npz"))

if __name__ == "__main__":
    what, arr, out, inputs, archs = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4].split(","), [tuple(int(v) for v in a.split("x")) for a in sys.argv[5].split(",")]; D = Data(arr)
    for d, w in archs:
        for inp in inputs:
            p = 800 if inp == "maps" else 1040; tag = f"{inp}_{d}x{w}"; f = out / "tune" / f"{tag}.json"; grid = GRID if d else GRID0; t = time.time()
            if what == "tune":
                if f.exists(): continue
                R, E = {}, []
                for sp in names(arr, "nb_dev17"):
                    data, te, y = D("nb_dev17", sp, inp); P, at = zip(*[fit(data, d, w, c, s) for c, s in batches(d, w, p, grid, [1] * len(grid))]); P = np.concatenate(P); E.append(sum(at, []))
                    for n, u, q in te: R.setdefault(u, []).append([cor(P[m][q], y[q]) for m in range(len(grid))])
                S = np.array([np.mean(R[u], 0) for u in sorted(R)]); m = S.mean(0); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(dict(weights=size(p, d, w), grid=grid, mean=m.tolist(), best=int(m.argmax()), people=sorted(R), r=S.tolist(), epochs=E)))
                print(f"tune {tag} {size(p, d, w):,} weights, {len(S)} people, best {grid[int(m.argmax())]} {m.max():.4f}, range over settings {m.min():.4f} to {m.max():.4f}, {time.time() - t:.0f} s", flush=True)
            else:
                b = json.loads(f.read_text()); c = [b["grid"][b["best"]]] * len(SEEDS)
                for set_ in sys.argv[6].split(","):
                    if set_ == "lodo" and inp != "maps": continue
                    t = time.time()
                    for sp in names(arr, set_):
                        o = out / set_ / tag / f"{sp}.npz"
                        if o.exists(): continue
                        data, te, y = D(set_, sp, inp); P, at = zip(*[fit(data, d, w, c_, s) for c_, s in batches(d, w, p, c, list(SEEDS))]); P = np.concatenate(P); o.parent.mkdir(parents=True, exist_ok=True); tmp = o.with_suffix(".tmp.npz"); np.savez(tmp, **{n: P[:, q].mean(0) for n, u, q in te}); os.replace(tmp, o); o.with_suffix(".json").write_text(json.dumps(dict(setting=c[0], epochs=sum(at, []))))
                    print(f"test {tag} {set_} done, {time.time() - t:.0f} s", flush=True)
    print("SWEEP_DONE", what, flush=True)
