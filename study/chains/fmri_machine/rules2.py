"""rules with a prior over the settings.  python rules2.py SET:DIR[:dev] ..."""
import sys; sys.path[:0] = ["/data/code/model22"]
from score_fill import *
def soft(L): W = np.exp(L - L.max(0)); return W / W.sum(0)
T_ = np.array([0, 1, 2, 4, 8, 16, 32, 64.]); PR = dict(flat=np.zeros(8), halving=-np.log(np.maximum(T_, 1)), mild=-.5 * np.log(np.maximum(T_, 1)), steep=-2 * np.log(np.maximum(T_, 1)))
CR = dict(evidence=lambda E: E[:, :, 0].sum(1, keepdims=True), evidence1=lambda E: E[:, :, 0], density=lambda E: E[:, :, 2].sum(1, keepdims=True), error=lambda E: -.5 * E[:, :, 1].sum(1, keepdims=True), error1=lambda E: -.5 * E[:, :, 1])
tab, heads = {}, []
for arg in sys.argv[1:]:
    set_, d1, *w = arg.split(":"); runs = [r for r in runs_of(set_, ["cf2"]) if not w or r["sub"] not in HELD]; Y = {r["run"]: r["Ynb"][FIRST:].astype(np.float64) for r in runs}; B = load(d1)
    for t, a in sorted({k[:2] for k in B if k[2] == "evidence"}):
        K = {k[2]: k for k in B if k[:2] == (t, a)}; G = sorted([k for k in K if k[0] == "g" and "_" in k], key=lambda k: float(k[1:].split("_")[0])); names = [n for n in B[K["evidence"]] if n in Y]; res = {}
        for n in names:
            P = np.stack([B[K[g]][n][0] for g in G]); E = np.asarray(B[K["evidence"]][n][0], float); N = P.shape[1]; masks = [((np.arange(N) // a) % 2 == b) for b in (0, 1)] if t == "gap" else [np.isfinite(P[0, :, 0])]
            sc = lambda p: one(p, Y[n], 0, (t, a), 2.1)[0] if t == "gap" else corr(p[masks[0]], Y[n][masks[0]]).mean()
            for j, g in enumerate(G): res.setdefault("fixed " + g[1:].split("_")[0], {})[n] = sc(P[j])
            for c, f in CR.items():
                for q, pr in PR.items():
                    x = np.full(P.shape[1:], np.nan)
                    for m, e in zip(masks, E): W = soft(f(e) + pr[:, None]); x[m] = (W[:, None] * P[:, m]).sum(0)
                    res.setdefault(f"{c} {q}", {})[n] = sc(x)
        U = sorted({person(n) for n in names}); v = {k: np.mean([np.mean([x[n] for n in names if person(n) == u]) for u in U]) for k, x in res.items()}; heads.append(f"{set_[:3]} {t}{a}"); [tab.setdefault(k, []).append(x) for k, x in v.items()]
b = np.array(tab["fixed 0"]); mx = np.max([tab[k] for k in tab if k.startswith("fixed")], 0); print(" " * 20 + " ".join(f"{h:>9s}" for h in heads) + "   mean loss against the best fixed setting of each column"); print("population weights  " + " ".join(f"{x:9.4f}" for x in b)); print("best fixed gain     " + " ".join(f"{x:+9.4f}" for x in mx - b))
for k in tab: print(f"{k:20s}" + " ".join(f"{x:+9.4f}" for x in np.array(tab[k]) - b) + f"   {np.mean(np.array(tab[k]) - mx):+.4f}")
