"""Heart rate from beat to beat against the fMRI, both ways in time, and the gain on fMRI volumes without the 0.15 Hz filter.   python xcorr.py held|nat|ucl"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from base import *
import numpy as np
name = sys.argv[1]; D = Data(name); c = D.c; score = lambda P, Y: c.corr(P, Y).mean(); s = D.s; raw = {}
for r in c.runs_of(s["set"], ["cf2"]):
    if r["run"] in {t["run"] for t in D.T.values()} and r.get("Yraw") is not None: raw[r["run"]] = np.asarray(r["Yraw"], float)
if name == "nat" and (OUT / "nat_belt.npz").exists(): zb = np.load(OUT / "nat_belt.npz"); raw = {t["run"]: zb[t["run"].split(":")[-1] + "|raw"].astype(float) for t in D.T.values() if t["run"].split(":")[-1] + "|raw" in zb.files}
print(name, "scans with unfiltered fMRI", len(raw), "of", len(D.T)); L = np.arange(-12, 24.01, .5)
def inst(i):
    b = D.h.beats(D.runs[i])[0]; rr = np.diff(b); ok = (rr > .4) & (rr < 1.8); m, v = ((b[1:] + b[:-1]) / 2)[ok], 60 / rr[ok]; med = np.median(v); v = np.clip(v, med * .6, med * 1.5); return m, v
def det(x): k = np.linspace(-1, 1, len(x)); P = np.vander(k, 5); return x - P @ np.linalg.lstsq(P, x, rcond=None)[0]
def xc(i, t, Y):
    m, v = inst(i); tt = (np.arange(c.FIRST, c.FIRST + len(Y)) + .5) * D.runs[i]["tr"]; y = det(Y[:, 6:7]); o = []
    for l in L: q = tt - l; ok = (q > m[0]) & (q < m[-1]); o.append(c.corr(det(np.interp(q[ok], m, v)[:, None]), y[ok])[0] if ok.sum() > 40 else np.nan)
    return np.array(o)
A = D.people(lambda i, t: xc(i, t, t["y"])); m = A.mean(0); print("r(rate at t - lag, global signal at t), filtered fMRI; t = middle of the volume"); print("  lag s:", *[f"{l:+.0f}" for l in L[::4]]); print("  r    :", *[f"{x:+.2f}" for x in m[::4]]); print("  highest", round(float(m.max()), 3), "at lag", L[m.argmax()], "| lowest", round(float(m.min()), 3), "at lag", L[m.argmin()]); pk = L[np.argmax(np.where((L > -8) & (L < 10), A, -9), 1)]; print("  peak lag of every person: median", np.median(pk), "quartiles", np.percentile(pk, [25, 75]), "| people with the peak at a positive lag:", int((pk > 0).sum()), "of", len(pk))
R = dict(lags=[float(x) for x in L], r=[float(x) for x in m], peaks=[float(x) for x in pk])
if raw:
    B = D.people(lambda i, t: xc(i, t, raw[t["run"]][c.FIRST:c.FIRST + len(t["y"])]) if t["run"] in raw else None); m2 = B.mean(0); print("  unfiltered fMRI: highest", round(float(m2.max()), 3), "at lag", L[m2.argmax()]); R["r_unfiltered"] = [float(x) for x in m2]
    f = lambda k: (lambda i, t: score(t[k], raw[t["run"]][c.FIRST:c.FIRST + len(t["y"])]) if t["run"] in raw else None); a, b = D.people(f("e0")), D.people(f("e1")); print("unfiltered volumes: without heart", show(a), "| gain", show(b - a)); R["gain_unfiltered"] = tint(b - a); R["people_unfiltered"] = [float(x) for x in b - a]
(OUT / f"xcorr_{name}.json").write_text(json.dumps(R)); print("XCORR_DONE")
