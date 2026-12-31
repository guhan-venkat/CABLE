"""Prints the tables of REPORT.md from ../results/patterns.json.   python tables.py"""
import json, math, statistics as st
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
J = json.loads((Path(__file__).resolve().parent.parent / "results/patterns.json").read_text()); SIG = J["signals"]; NAME = dict(cuneus="visual cortex (cuneus)", heschl="Heschl's gyrus", mfg="middle frontal gyrus", precuneus="precuneus", putamen="putamen", thalamus="thalamus", **{"global": "global signal"}); A, B = J["numbers"]["neurobolt"], J["numbers"]["ds003768"]
def f(x, d=2, sign=False):
    q = Decimal(str(x)).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP); s = f"{abs(q):.{d}f}"; s = s[1:] if s.startswith("0.") else s; return ("-" if q < 0 else "+" if sign and q > 0 else "") + s
iv = lambda v, d=2, sign=False: f"{f(v[0], d, sign)} [{f(v[1], d)}, {f(v[2], d)}]"
def fact(n, a, b, w, s, people): v = n["facts"][a][b][w][s]; return f"{iv(v, 2, True)}, {v[3]}/{people}"
print("| Relation (posterior channels) | Delay | NeuroBOLT, predicted | NeuroBOLT, measured | ds003768, predicted | ds003768, measured |\n|---|---|---|---|---|---|")
for lab, b, w, s in (("alpha, visual cortex", "alpha", "late", "cuneus"), ("beta 17-23 Hz, visual cortex", "beta", "late", "cuneus"), ("alpha, precuneus", "alpha", "late", "precuneus"), ("alpha, thalamus", "alpha", "early", "thalamus"), ("alpha, thalamus", "alpha", "late", "thalamus"), ("theta, global signal", "theta", "early", "global"), ("delta, global signal", "delta", "early", "global")):
    print(f"| {lab} | {'2.5 to 4.9 s' if w == 'early' else '5.7 to 8.1 s'} | " + " | ".join(fact(n, a, b, w, s, n["people"]) for n in (A, B) for a in ("raw|pred", "raw|real")) + " |")
print("\n| Alpha, posterior channels | NeuroBOLT, predicted | NeuroBOLT, measured | ds003768, predicted | ds003768, measured |\n|---|---|---|---|---|")
for lab, k in (("thalamus highest at (s)", "thalamus_up"), ("visual cortex lowest at (s)", "cuneus_down"), ("thalamus ahead by (s)", "thalamus_earlier_by")):
    for x, tag in (("", ""), ("_in", ", global signal removed")): print(f"| {lab}{tag} | " + " | ".join(iv(n["alpha_timing"][a + x][k], 1) for n in (A, B) for a in ("raw|pred", "raw|real")) + " |")
print("\n| Signal | NeuroBOLT, all cells | scalp pattern only | one person | ds003768, all cells | scalp pattern only | one person |\n|---|---|---|---|---|---|---|")
def z(o):
    for x in o:
        if isinstance(x, list): yield from z(x)
        else: yield math.atanh(x / 1000)
def exact(n, s):                                                     # from the maps themselves, so that nothing is rounded twice
    m = J["maps"]["neurobolt" if n is A else "ds003768"]; i = SIG.index(s); a, b = list(z(m["model"]["r1000"][i])), list(z(m["measured"]["r1000"][i])); ma, mb = sum(a) / len(a), sum(b) / len(b); g = n["model_vs_real"]["raw"][s]["group"]
    r = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)); assert abs(r - g[0]) < .0011, (r, g); return [round(r, 5), *g[1:]]
for s in SIG: print(f"| {NAME[s]} | " + " | ".join(f"{iv(exact(n, s))} | {iv(n['model_vs_real']['scalp'][s]['group'])} | {f(n['model_vs_real']['raw'][s]['one_person'][0])}" for n in (A, B)) + " |")
X = J["two_sets"]; cols = ["model, model", "measured, measured", "model neurobolt, measured ds003768", "model, model, scalp pattern only", "measured, measured, scalp pattern only", "model, model, global removed", "measured, measured, global removed"]
print("\n| Signal | model, model | measured, measured | model NeuroBOLT, measured ds003768 | scalp pattern only: model | measured | global signal removed: model | measured |\n|---|---|---|---|---|---|---|---|")
for s in SIG: print(f"| {NAME[s]} | " + " | ".join(iv(X[c][s]) if s in X[c] else "-" for c in cols) + " |")
print("\n| Thalamus minus the mean of four cortical signals | Delay | NeuroBOLT, predicted | NeuroBOLT, measured | ds003768, predicted | ds003768, measured |\n|---|---|---|---|---|---|")
for b in ("alpha", "beta", "theta", "delta"):
    for w, d in (("early", "2.5 to 4.9 s"), ("late", "5.7 to 8.1 s")): print(f"| {b} | {d} | " + " | ".join((lambda v, p: f"{iv(v, 2, True)}, {v[3]}/{p}")(n["thalamus_minus_cortex"][a]["bands"][b][w], n["people"]) for n in (A, B) for a in ("raw|pred", "raw|real")) + " |")
print("\n| Removed from EEG and fMRI | mean size of r, measured | alpha, visual cortex | alpha, thalamus | theta, global | delta, global |\n|---|---|---|---|---|---|")
for n, nm, arms in ((A, "NeuroBOLT", (("raw", "nothing"), ("sham", "heart of another person"), ("body", "own heart"))), (B, "ds003768", (("raw", "nothing"), ("sham", "heart and movement of another person"), ("heart", "own heart"), ("body", "own heart and movement")))):
    for a, lab in arms: q = n["facts"][a + "|real"]; print(f"| {nm}: {lab} | {f(st.mean(n['size'][a + '|real'].values()), 3)} | {iv(q['alpha']['late']['cuneus'])} | {iv(q['alpha']['early']['thalamus'])} | {iv(q['theta']['early']['global'])} | {iv(q['delta']['early']['global'])} |")
