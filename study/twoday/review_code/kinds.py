"""Saved predictions, 12 members: the gain of the minutes arms by kind of tested run. People as units, exact sign flip."""
import numpy as np
from engine import *
T = "/data/nat/model/cal/parts/nat%d__m%02d.npz"; F = {(k, m): np.load(T % (k, m)) for k in range(6) for m in range(1, 13)}; R = {}
for k in range(6):
    for key in F[k, 1].files:
        a, r = key.split("|")
        if a in ("pop", "day", "day5", "day10", "day20", "rest", "same", "daym"): R[key] = r7(np.mean([F[k, m][key].astype(float) for m in range(1, 13)], 0), Y0[r])
film = lambda r: task(r) not in ("rest", "checker", "inscapes")
def out(name, sel, a, b="pop"):
    o = []
    for d in (1, 0, None):
        v = [np.mean([R[f"{a}|{i}"] - R[f"{b}|{i}"] for i in L]) for q in TESTED for L in [[i for k in ((0, 1) if d is None else (d,)) for i in day_of(q, k) if sel(i) and f"{a}|{i}" in R and f"{b}|{i}" in R]] if L]; o.append(f"n {len(v)} {line(v)}")
    print(f"{name:34s} {a:5s} - {b:5s} day 2 {o[0]} | day 1 {o[1]} | both {o[2]}")
has = {r for r in Y0 if f"rest|{r}" in R}
for a in ("day5", "day10", "rest", "day20", "day"): out("rest runs with the rest arm", lambda r: r in has, a)
for a in ("day5", "day10", "day20", "day"): out("films", film, a)
for a in ("day5", "day10", "day20", "day"): out("all runs", lambda r: True, a)
out("all runs", lambda r: True, "day", "day20"); out("all runs", lambda r: True, "day", "day10")
