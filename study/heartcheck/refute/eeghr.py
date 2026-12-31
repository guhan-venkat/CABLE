"""How well the EEG predicts the heart rate in new people (member 1, fitted for it), and how close CABLE's predicted fMRI is to that.   python eeghr.py held|nat|ucl"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from base import *
import numpy as np
name = sys.argv[1]; D = Data(name); c = D.c; f = next(iter(OUT.glob(f"refit_{name}_m01_base*.npz"))); z = np.load(f); R = {}
rate = lambda i: D.HR[i][D.VR[i][1], :1]; p = lambda t: z[f"none|{t['run']}"].astype(float)
for lab, g in (("EEG predicts the heart rate, r", lambda i, t: c.corr(p(t)[:, 13:14], rate(i))[0]), ("EEG predicts the spread, r", lambda i, t: c.corr(p(t)[:, 14:15], D.HR[i][D.VR[i][1], 1:2])[0]), ("EEG predicts the global signal, r", lambda i, t: c.corr(p(t)[:, 6:7], t["y"][:, 6:7])[0]), ("r between EEG-predicted rate and EEG-predicted global signal", lambda i, t: c.corr(p(t)[:, 13:14], p(t)[:, 6:7])[0]), ("measured rate at the volume and measured global signal, r", lambda i, t: c.corr(rate(i), t["y"][:, 6:7])[0])):
    v = D.people(g); R[lab] = [float(x) for x in v]; print(f"{name} {lab:62s} {show(v)}")
(OUT / f"eeghr_{name}.json").write_text(json.dumps(R)); print("EEGHR_DONE")
