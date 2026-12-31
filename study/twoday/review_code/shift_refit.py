"""The EEG is read s whole volumes later (s > 0) or earlier (s < 0) than it should be, in all runs, and everything is fitted again (population and personal step).
Two windows: the model's own (0.8 to 24 s before the volume) and a narrow one (one 0.8 s bin smoothed over 1.5 s around a lag of 5.6 s, the usual delay of the fMRI response).
A wrong time zero would show as a peak away from 0.     python shift_refit.py MEMBER WINDOW(full|narrow) SHIFTS"""
import sys, time, numpy as np, json
from engine import *
m, win, shifts = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]; Z = np.load(f"/data/rev/Z/{m}.npz"); lags = np.arange(1, 31) if win == "full" else np.arange(5, 10); t0 = time.time(); out = {}
for s in shifts:
    v = {}
    for k in range(6):
        F = Fold(Z, k, shift=s, lags=lags, sd=1.5)
        for q in sorted(F.out):
            for d in (1, 0):
                T, O = day_of(q, d), day_of(q, 1 - d); cache = {}
                for i in T:
                    K = tuple(j for j in O if ok_pair(i, j)); cut = slice(12 if s < 0 else 0, None)
                    if not K: continue
                    if K not in cache: cache[K] = F.weights([F.stat(j) for j in K])
                    v.setdefault(("pop", d, q), []).append(r7(F.G[i] @ F.w, Y0[i])); v.setdefault(("day", d, q), []).append(r7(F.G[i] @ cache[K], Y0[i]))
            F.forget()
    x = {a: {d: np.array([np.mean(v[a, d, q]) for q in TESTED if (a, d, q) in v]) for d in (0, 1)} for a in ("pop", "day")}; out[s] = {a: {d: x[a][d].tolist() for d in x[a]} for a in x}
    print(f"{m} {win} shift {s:+d} volumes ({s * 2.1:+.1f} s): day 2 pop {x['pop'][1].mean():.4f} day {x['day'][1].mean():.4f} gain {line(x['day'][1] - x['pop'][1])} | day 1 pop {x['pop'][0].mean():.4f} day {x['day'][0].mean():.4f} gain {(x['day'][0] - x['pop'][0]).mean():+.4f}   {time.time() - t0:.0f} s", flush=True)
json.dump(out, open(f"/data/rev/out/shift_{m}_{win}.json", "w"))
