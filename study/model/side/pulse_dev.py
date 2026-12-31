"""Exploration on ds003768 rest: does the beat-to-beat size of the heartbeat artifact add to CABLE and to CABLE with the heart?"""
import sys; sys.path[:0] = ["/data/code/model18"]
src = open("/data/code/model18/heart_dev.py").read(); exec(compile(src[:src.index("C = M[next(iter(M))]")], "heart_dev", "exec"))
PU = Path("/data/out/h/pulse"); miss = []
def pulse_rows(rn, n):
    s, k = rn["run"].split("-scan"); f = PU / f"sub-{int(s[3:]):02d}_task-rest_run-{int(k)}.npz"
    if not f.exists(): miss.append(rn["run"]); return None
    z = np.load(f); t = z["t"] + .6; ok = ~z["loud"] & (z["gain"] > .1); g = np.log(z["gain"][ok]); sz = np.log(z["size"][ok]); lg = z["lag"][ok]; t = t[ok]; x = np.full((n, 5), np.nan)      # the window of a beat ends about .6 s after its R wave
    for i in range(n):
        b = (i + 1) * .8; q = (t > b - 12) & (t <= b)
        if q.sum() >= 4: x[i] = g[q][-4:].mean(), g[q].mean(), np.log(g[q].std() + .01), sz[q][-4:].mean(), lg[q].mean()
    a = np.isfinite(x[:, 0]); return x[np.maximum.accumulate(np.where(a, np.arange(n), np.argmax(a)))]
PR = [pulse_rows(r_, len(h)) for r_, h in zip(runs, HR)]; print("missing", miss)
if miss: raise SystemExit
BASE = HR; HR = [np.c_[h, p] for h, p in zip(BASE, PR)]
for n0, C in M.items():
    c = r(C); print(f"\nbase {n0}: {c.mean():.4f}")
    for nm, cols in {"rate + spread": (0, 1), "gain, 4 beats": (4,), "gain, 12 s": (5,), "spread of gain": (6,), "size, 4 beats": (7,), "timing": (8,), "gain 4 + 12 s + spread": (4, 5, 6), "rate + spread + gain 4 + spread of gain": (0, 1, 4, 6), "all": (0, 1, 4, 5, 6, 7, 8)}.items():
        P = fit(cols); t_ = r(stack(C, P)); print(f"  {nm:42s} alone {ci(r(P))} | beyond {partial(P, C):+.3f} | together {t_.mean():.4f}, gain {ci(t_ - c)}", flush=True)
