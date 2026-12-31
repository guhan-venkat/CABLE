"""Rank correlation of alertness with the coupling of theta and delta to the global signal, 2.5 to 4.9 s, over all 26 channels and over the posterior ones.   python drowsy.py maps_SET.npz"""
import sys, numpy as np
from scipy.stats import spearmanr
z = np.load(sys.argv[1]); R, P = z['raw|real'].astype(float), z['raw|pred'].astype(float); post = [6, 7, 8, 9, 14, 15, 19, 20, 21]; al = z['alert']
for tag, M in (('measured', R), ('predicted', P)):
    for b, bins in (('theta', [1, 2]), ('delta', [0])):
        G = M[:, 6][:, :, bins][..., [1, 2, 3, 4]]; r1, r2 = spearmanr(al, G.mean((1, 2, 3))), spearmanr(al, G[:, post].mean((1, 2, 3))); print(sys.argv[1][-12:-4], tag, b, f"all 26 channels rho {r1[0]:.2f} (p {r1[1]:.4f}) | posterior channels rho {r2[0]:.2f} (p {r2[1]:.4f})")
