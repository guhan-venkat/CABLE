"""After the lock, exploratory: is the main result locked to the flicker, or is it a drift over the run?   python after3.py FITDIR OUT.json
1 r of the cuneus after the prediction is moved by whole cycles (19, 38, 57 volumes are 1, 2, 3 cycles of 40 s) and by half cycles, only over volumes that stay inside the run (no wrap)
2 r after a straight line, or a cubic, is taken out of prediction and truth
3 split into the mean course over the cycle and the rest: r of the two parts, and how much of the covariance each carries
4 predicted group maps of two kinds of EEG against each other, for the model and for the 1,000 models with a broken link"""
import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
FOUR = ["Occipital pole", "Inferior occipital gyrus", "Calcarine cortex posterior", "Descending occipital gyrus"]; N = [np.load(f) for f in sorted(Path(sys.argv[1]).glob("N_f?.npz"))]; names = [str(n) for n in N[0]["names"]]; ix = [names.index(n) for n in FOUR]; cu = S.seven(names)[0]; g = S.group
PP = {str(r): z["P"][i] for z in N for i, r in enumerate(z["test"])}; T = {n: S.truth(n)[0] for n in S.CHK}; o = {}; pairs = lambda k, v="": [(r, n) for r in sorted(PP) if S.kind(r) == k and S.version(r) == v for n in S.truth_of(r)]
def per(f, P): return g(list(S.by_person({(r, n): f(r, n) for r, n in P}).values()))
def moved(a, b, s): return float(S.corr(a[s:], b[:len(b) - s]) if s >= 0 else S.corr(a[:s], b[-s:]))
def detr(x, d): t = np.linspace(-1, 1, len(x)); return x - np.polyval(np.polyfit(t, x, d), t)
def split(x, p):
    """part that repeats over the cycles: 20 bins of 2 s after S 1 (cycles 2 to 5 and the end of cycle 1), and the rest"""
    b = ((S.V * S.TR - S.OFFSET(p)) % 40 // 2.5).astype(int); inside = S.V * S.TR - S.OFFSET(p) < 200; c = np.zeros_like(x); [c.__setitem__(b == k, x[(b == k) & inside].mean()) for k in range(16)]; return c - c.mean(), (x - x.mean()) - (c - c.mean())
for reg, cols in (("cuneus", [cu]), ("four regions", ix)):
    q = o[reg] = {}
    for k, v in (("out", ""), ("off", ""), ("on", ""), ("out", "n"), ("off", "n"), ("on", "n")):
        P = pairs(k, v); m = lambda f: per(lambda r, n: float(np.mean([f(PP[r][:, c].astype(float), T[n][:, c], S.person(r)) for c in cols])), P); w = q[("notch " if v else "plain ") + k] = {}
        w["as it is"] = m(lambda a, b, p: moved(a, b, 0)); w["straight line out"] = m(lambda a, b, p: float(S.corr(detr(a, 1), detr(b, 1)))); w["cubic out"] = m(lambda a, b, p: float(S.corr(detr(a, 3), detr(b, 3))))
        for c in (1, 2, 3): w[f"prediction moved by {c} cycle(s), both directions"] = m(lambda a, b, p: (moved(a, b, 19 * c) + moved(a, b, -19 * c)) / 2)
        w["prediction moved by half a cycle, both directions"] = m(lambda a, b, p: (moved(a, b, 10) + moved(a, b, -9)) / 2)
        w["repeating part: its r"] = m(lambda a, b, p: float(S.corr(split(a, p)[0], split(b, p)[0]))); w["rest: its r"] = m(lambda a, b, p: float(S.corr(split(a, p)[1], split(b, p)[1])))
        w["share of r from the repeating part (sum with next = r)"] = m(lambda a, b, p: float((split(S.zs(a), p)[0] * split(S.zs(b), p)[0]).mean())); w["share of r from the rest"] = m(lambda a, b, p: float((split(S.zs(a), p)[1] * split(S.zs(b), p)[1]).mean()))
rr = lambda x, y: float(np.corrcoef(x, y)[0, 1]); M = {}
for v in ("", "n"):
    for k in ("out", "off", "on"):
        P = {}; [P.setdefault(S.person(str(r)), []).append((z["size0"][i][:64], z["size"][:, i, :64])) for z in N for i, r in enumerate(z["test"]) if S.kind(str(r)) == k and S.version(str(r)) == v]; M[k, v] = {p: (np.mean([a for a, _ in x], 0), np.mean([b for _, b in x], 0)) for p, x in P.items()}
    for a, b in (("out", "on"), ("out", "off"), ("off", "on")):
        A, B = M[a, v], M[b, v]; q = sorted(set(A) & set(B)); ob = rr(np.mean([A[p][0] for p in q], 0), np.mean([B[p][0] for p in q], 0)); sa, sb = np.mean([A[p][1] for p in q], 0), np.mean([B[p][1] for p in q], 0); nu = np.array([rr(x, y) for x, y in zip(sa, sb)]); o[f"{'notch' if v else 'plain'} group maps, {a} against {b}"] = dict(model=round(ob, 3), broken_link_median=round(float(np.median(nu)), 3), broken_link_5_to_95=[round(float(x), 3) for x in np.quantile(nu, [.05, .95])])
json.dump(o, open(sys.argv[2], "w"), indent=1); f = lambda q: f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] p {q['p']:.4f} above {q['above']}/{q['n']}" if "lo" in q else q
for reg in ("cuneus", "four regions"):
    for k, w in o[reg].items(): print(reg, k); [print("    ", n.ljust(58), f(x)) for n, x in w.items()]
[print(n, x) for n, x in o.items() if "maps" in n]
