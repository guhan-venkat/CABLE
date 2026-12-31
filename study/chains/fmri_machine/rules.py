"""compare rules that decide how personal the EEG weights are, from the saved predictions and criteria of every setting.  python rules.py SET DIR [dev]"""
import sys; sys.path[:0] = ["/data/code/model21"]
from score_fill import *
set_, d1 = sys.argv[1:3]; who = sys.argv[3] if len(sys.argv) > 3 else "all"; runs = [r for r in runs_of(set_, ["cf2"]) if who == "all" or r["sub"] not in HELD]; Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; B = load(d1); pop = B[next(k for k in B if k[0] == "pop")]
def ci(d): h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return f"{d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}] {int((d>0).sum())}/{len(d)}"
def soft(L): W = np.exp(L - L.max(0)); return W / W.sum(0)
def hard(L): W = np.zeros_like(L); W[np.argmax(L, 0), np.arange(L.shape[1])] = 1; return W
RULES = {}
for i, nm in ((0, "evidence"), (2, "density 20"), (4, "density 40")): RULES[nm + ", pooled"] = lambda E, i=i: soft(E[:, :, i].sum(1, keepdims=True)); RULES[nm + ", per signal"] = lambda E, i=i: soft(E[:, :, i])
for i, nm in ((1, "error 20"), (3, "error 40")): RULES[nm + ", best, pooled"] = lambda E, i=i: hard(-E[:, :, i].sum(1, keepdims=True)); RULES[nm + ", best, per signal"] = lambda E, i=i: hard(-E[:, :, i]); RULES[nm + ", weighted, pooled"] = lambda E, i=i: soft(-.5 * E[:, :, i].sum(1, keepdims=True))
for t, a in sorted({k[:2] for k in B if k[2] == "evidence"}):
    K = {k[2]: k for k in B if k[:2] == (t, a)}; G = sorted([k for k in K if k[0] == "g" and "_" in k], key=lambda k: float(k[1:].split("_")[0])); names = [n for n in B[K["evidence"]] if n in Y]; res = {}
    for n in names:
        P = np.stack([B[K[g]][n][0] for g in G]); E = np.asarray(B[K["evidence"]][n][0], float); N = P.shape[1]; masks = [((np.arange(N) // a) % 2 == b) for b in (0, 1)] if t == "gap" else [np.isfinite(P[0, :, 0])]
        def sc(p): return np.mean([one(p, Y[n], 0, (t, a), 2.1)[0]]) if t == "gap" else corr(p[masks[0]], Y[n][masks[0]]).mean()
        for j, g in enumerate(G): res.setdefault("fixed " + g[1:].split("_")[0], {})[n] = sc(P[j])
        for nm, f in RULES.items():
            q = np.full(P.shape[1:], np.nan)
            for m, e in zip(masks, E): W = f(e); q[m] = (W[:, None] * P[:, m]).sum(0)
            res.setdefault(nm, {})[n] = sc(q)
    U = sorted({person(n) for n in names}); v = {k: np.array([np.mean([x[n] for n in names if person(n) == u]) for u in U]) for k, x in res.items()}; b = v["fixed 0"]
    print(f"== {set_} {t} {a}, {len(U)} people. population weights {b.mean():.4f} | " + " ".join(f"{k[6:]}:{x.mean():.4f}" for k, x in v.items() if k.startswith("fixed")))
    for k in RULES: print(f"   {k:32s} {v[k].mean():.4f}  {ci(v[k] - b)}")
