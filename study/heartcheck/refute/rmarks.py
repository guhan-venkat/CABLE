"""NeuroBOLT files carry R marks set by the authors of the data (event 'R'). Agreement of the saved beats with them, and the gain when the locked model reads the authors' marks instead."""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from base import *
import numpy as np, mne, detect as d
D = Data("held"); c = D.c; score = lambda P, Y: c.corr(P, Y).mean(); B = {}
for i, t in D.T.items():
    raw = mne.io.read_raw_eeglab(f"/data/evidence/neurobolt_data/EEG/{t['run']}_eeg.set", preload=False, verbose="ERROR"); on = np.array(raw.annotations.onset); de = np.array([x.strip() for x in raw.annotations.description]); t0 = on[de == "R149"].min(); B[i] = np.sort(on[de == "R"]) - t0; b = D.h.beats(D.runs[i])[0]; q = d.agree(b, B[i], 0, 1205); print(t["run"], "marks", len(B[i]), "saved", len(b), "F1 %.4f offset %.3f r of the rate %.3f" % (q["f1"], q["off"], q["r"]))
b0 = D.people(lambda i, t: score(t["e0"], t["y"])); g = D.people(lambda i, t: score(D.pred(i, D.mapof(i, D.rowsof(D.runs[i], B[i]))), t["y"])) - b0; print("gain with the authors' own marks:", show(g)); (OUT / "rmarks_held.json").write_text(json.dumps(dict(gain=tint(g), people=[float(x) for x in g]))); print("RMARKS_DONE")
