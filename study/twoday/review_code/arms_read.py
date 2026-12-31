"""Reads arms_*.npz: minutes picked in other ways; same day against other day with films only.   python arms_read.py m11,m01,m12"""
import sys, numpy as np
from engine import *
ms = sys.argv[1].split(","); Z = [np.load(f"/data/rev/out/arms_{m}.npz") for m in ms]; keys = set(Z[0].files); mean = lambda k: np.mean([z[k].astype(float) for z in Z], 0); R = {k: r7(mean(k), Y0[k.split("|")[1]]) for k in keys}
def g(a, q, d, b="pop"):
    L = [i for i in day_of(q, d) if f"{a}|{i}" in R and f"{b}|{i}" in R]; return np.mean([R[f"{a}|{i}"] - R[f"{b}|{i}"] for i in L]) if L else np.nan
def show(name, a, b="pop"):
    x = {}
    for d in (1, 0): x[d] = np.array([np.mean([g(s, q, d, b) for s in a]) for q in TESTED])
    both = np.nanmean([x[0], x[1]], 0); o = [f"{t} {line(v[np.isfinite(v)])}" for t, v in (("day 2", x[1]), ("day 1", x[0]), ("both", both))]; print(f"{name:34s} " + " | ".join(o), flush=True)
print("members", ms); show("all of the other day", ["day"])
for mi in (5, 10, 20):
    for a, t in (("first", "first minutes recorded (locked)"), ("spread", "same share of every run"), ("rest", "rest run first"), ("late", "last run first"), ("nock", "checkerboard left out")): show(f"{mi} min, {t}", [f"{a}{mi}"])
    show(f"{mi} min, runs in random order", [f"rnd{mi}-{c}" for c in "abcd"])
show("same day, all of it", ["sameall"]); show("same day, equal volumes, whole runs", ["dsame"]); show("other day, equal volumes, whole runs", ["dother"]); show("same minus other day, whole runs", ["dsame"], "dother"); show("films only: same day", ["fsame"]); show("films only: other day", ["fother"]); show("films only: same minus other", ["fsame"], "fother")
