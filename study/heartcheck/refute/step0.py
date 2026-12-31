"""Do the saved numbers come out again, and are the recovered weights exact?"""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from base import *
import numpy as np, time
for name in sys.argv[1:]:
    t0 = time.time(); D = Data(name); c = D.c; a = D.people(lambda i, t: c.corr(t["e0"], t["y"]).mean()); b = D.people(lambda i, t: c.corr(t["e1"], t["y"]).mean()); o = D.people(lambda i, t: c.corr(t["o1"], t["y"]).mean())
    rec = max(float(np.abs(D.pred(i, D.mapof(i, D.HR[i])) - t["e1"]).max()) for i, t in D.T.items()); same = max(float(np.abs(D.rowsof(D.runs[i], D.h.beats(D.runs[i])[0])[:, :2] - D.HR[i][:, :2]).max()) for i in D.T)
    print(f"{name}: {len(D.T)} scans {len(a)} people | {a.mean():.4f} -> {b.mean():.4f} gain {show(b - a)} | other heart {show(o - a)} | recovered weights: largest error {D.err:.1e}, prediction rebuilt within {rec:.1e}, own rows() equal within {same:.1e} | {time.time()-t0:.0f}s")
    print("   picks without / with:", {k: v for k, v in list(D.pick.items())[:9]})
    # size of the heart part against the EEG part in the prediction, and the two alone inside the model
    print("   inside the model: EEG part alone r", show(D.people(lambda i, t: c.corr(t["E"], t["y"]).mean())), "| heart part alone r", show(D.people(lambda i, t: c.corr(t["H"] @ D.W[t["split"]], t["y"]).mean())), "| SD heart part / EEG part", np.round(D.people(lambda i, t: ((t["H"] @ D.W[t["split"]]).std(0) / t["E"].std(0)).mean()).mean(), 3))
