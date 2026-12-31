"""The weights of the heart rate and of its spread against the delay, as the saved models hold them (average member), for one set.   python kernel.py held|nat|ucl"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from base import *
import numpy as np
D = Data(sys.argv[1]); l = np.arange(1, 31) * .8; K = []
for sp, W in D.W.items(): w = W.reshape(D.Bl.shape[1], 2, 7); K.append(np.einsum("lb,bks->lks", D.Bl, w))
K = np.array(K); k = K.mean(0); np.save(OUT / f"kernel_{sys.argv[1]}.npy", k); np.set_printoptions(precision=2, suppress=True, linewidth=250)
print("delay s          ", l[:20]); print("rate -> global   ", k[:20, 0, 6] * 10); print("rate -> regions  ", k[:20, 0, :6].mean(1) * 10); print("spread -> global ", k[:20, 1, 6] * 10); print("largest at", l[k[:, 0, 6].argmax()], "s, smallest at", l[k[:, 0, 6].argmin()], "s")
t = l; f = .6 * t ** 2.7 * np.exp(-t / 1.6) - 16 / np.sqrt(2 * np.pi * 9) * np.exp(-.5 * (t - 12) ** 2 / 9); print("r with the published cardiac response function (Chang 2009), global:", round(float(np.corrcoef(f, k[:, 0, 6])[0, 1]), 3), "| best shift of it:", max(((round(float(np.corrcoef(np.interp(t + s, t, f, left=0, right=0), k[:, 0, 6])[0, 1]), 3), s) for s in np.arange(-4, 6, .4))))
# how fast is the course that the heart adds: size of the added part by frequency
from scipy.signal import welch
P = []
for i, t_ in D.T.items():
    n = len(t_["y"]);
    if n < 128: continue
    f_, a = welch(t_["H"] @ D.W[t_["split"]], 1 / D.runs[i]["tr"], nperseg=64, axis=0); _, b = welch(t_["E"], 1 / D.runs[i]["tr"], nperseg=64, axis=0); P.append(np.stack([a[:, 6] / a[:, 6].sum(), b[:, 6] / b[:, 6].sum()]))
P = np.mean(P, 0); print("share of variance above .05 Hz in the predicted global signal: heart part", round(float(P[0][f_ > .05].sum()), 2), "EEG part", round(float(P[1][f_ > .05].sum()), 2)); print("KERNEL_DONE")
