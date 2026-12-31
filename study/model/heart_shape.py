"""The response to a change in heart rate that the linear model learns from each data set (heart alone, no EEG), beside the published curve of Kassinopoulos and Mitsis 2019.
    EVIDENCE=... python heart_shape.py OUT.json NAME=SET ...        SET as in cablea.py; all people of the set are used for the fit (this is a description, not a test)
The model sees heart rate as a mean over four beat intervals, every 0.8 s, at lags of 0.8 to 24 s. The response to a brief change of the rate itself is that mean (0.2 to 4 s wide) convolved with the weights over lags. Both curves are scaled to a peak of 1."""
import json, sys; from heart_curves import *
from cablea import lag_basis, lagged
sys.path.insert(0, "/data/code/swap"); import swap
Bl = np.asarray(lag_basis()); L = np.arange(len(Bl)) * .8      # a bin ends 0 to 0.8 s (lag 1), 0.8 to 1.6 s (lag 2), ... before the volume; box averages over that range
print("lags x functions", Bl.shape); tt = np.arange(0, 24.01, .1); pub = np.interp(tt, u, CURVES["kassinopoulos2019"]); pub = pub / pub.max(); old = np.interp(tt, u, CURVES["chang2009"]); old = old / old.max(); out = dict(t=tt.round(1).tolist(), published=pub.round(4).tolist(), chang2009=old.round(4).tolist())
one = lambda s: ((s >= .2) & (s < 4.0)) / 3.8; box = lambda s: np.mean([one(s - j) for j in np.arange(.025, .8, .05)], 0)
for a in sys.argv[2:]:
    name, set_ = a.split("="); runs = runs_of(set_, ["cf2"]); subs = [r["sub"] for r in runs]; VR = [vols(r) for r in runs]; ix = list(range(len(runs))); HR = {i: rows(runs[i]) for i in ix}; Y = [zs(r["Ynb"][FIRST:].astype(np.float64)) for r in runs]
    X = maps(HR, ix, ix, VR); P, info = swap.linear(X, Y, subs, ix, ix, [1., 3., 10., 30., 100., 300., 1000., 3000.], .3); w = np.linalg.lstsq(np.concatenate([X[i] for i in ix]), np.concatenate([P[i] for i in ix]).astype(float), rcond=None)[0]
    # which column belongs to which lag function: found with unit inputs instead of being assumed
    e = np.zeros((60, 2)); e[30, 0] = 1; row = np.arange(31, 31 + len(Bl)); K = lagged(e, np.ones(2), row, lag_basis())                            # response at 1, 2, ... bins after one unit of heart rate in bin 30
    k = K @ w; h = sum(np.outer(box(tt - L[l]), k[l]) for l in range(len(L)))                                                   # time x 7
    s = h[:, 6] / h[:, 6].max(); c = float(np.corrcoef(s, pub)[0, 1]); c2 = float(np.corrcoef(s, old)[0, 1]); z = lambda q: float(tt[np.argmax(q)]); m = lambda q: float(tt[np.argmin(q)])
    out[name] = dict(people=len(set(subs)), runs=len(runs), global_=s.round(4).tolist(), all_=(h / h.max(0)).round(4).T.tolist(), r_published=c, r_chang2009=c2, weights_over_lag=k[:, 6].round(4).tolist())
    print(name, info, f"peak {z(s):.1f} s, trough {m(s):.1f} s ({s.min():.2f}); published peak {z(pub):.1f}, trough {m(pub):.1f} ({pub.min():.2f}); r with the published curve {c:.3f}, with Chang 2009 {c2:.3f}"); print("   weights over lag", k[:, 6].round(3))
json.dump(out, open(sys.argv[1], "w"))
