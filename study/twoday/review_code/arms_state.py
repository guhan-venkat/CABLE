"""Ten or twenty minutes known: does the kind of known run matter for the kind of tested run? Three members.  rest first = the resting run then others in order; last run first = nearly always films."""
import sys, numpy as np
from engine import *
Z = [np.load(f"/data/rev/out/arms_{m}.npz") for m in ("m11", "m01", "m12")]; keys = set(Z[0].files); R = {k: r7(np.mean([z[k].astype(float) for z in Z], 0), Y0[k.split("|")[1]]) for k in keys}; film = lambda r: task(r) not in ("rest", "checker", "inscapes")
for tested, sel in (("films", film), ("rest", lambda r: task(r) == "rest"), ("checkerboard and Inscapes", lambda r: task(r) in ("checker", "inscapes"))):
    for a, n in (("rest10", "10 min, resting run"), ("late10", "10 min, last runs (films)"), ("spread10", "10 min, a share of every run"), ("rest20", "20 min, resting run first"), ("late20", "20 min, last runs (films)"), ("spread20", "20 min, a share of every run"), ("day", "all")):
        o = []
        for d in (1, 0, None):
            v = [np.mean([R[f"{a}|{i}"] - R[f"pop|{i}"] for i in L]) for q in TESTED for L in [[i for k in ((0, 1) if d is None else (d,)) for i in day_of(q, k) if sel(i) and f"{a}|{i}" in R]] if L]; o.append(line(v))
        print(f"tested {tested:26s} known {n:30s} day 2 {o[0]} | day 1 {o[1]} | both {o[2]}")
D = {}
for m_ in ("10", "20"):
    g = lambda q, sel, a, b: (lambda L: np.mean([R[f"{a}|{i}"] - R[f"{b}|{i}"] for i in L]) if L else np.nan)([i for k in (0, 1) for i in day_of(q, k) if sel(i) and f"{a}|{i}" in R]); r = np.array([g(q, lambda x: task(x) == "rest", "rest" + m_, "late" + m_) for q in TESTED]); f = np.array([g(q, film, "late" + m_, "rest" + m_) for q in TESTED]); D[m_] = (r, f)
    print(f"{m_} min, matched minus not matched kind of known run: rest tested {line(r[np.isfinite(r)])} | films tested {line(f[np.isfinite(f)])} | mean of the two {line(np.nanmean([r, f], 0))}")
