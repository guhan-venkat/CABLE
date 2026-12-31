"""Is the leftover map (measured minus predicted) really a copy of the measured map, or do the two share the noise of the same fMRI?   python left.py maps_SET.npz
The leftover holds all the noise of the measured signal, so the two maps of the same people must correlate. Halves of the people that do not overlap share no noise: 300 random halves."""
import sys
import numpy as np
z = np.load(sys.argv[1]); SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; D = z["delay"]; n = len(z["people"]); L, R, P = [z[f"raw|{k}"].astype(np.float64).reshape(n, 7, -1) for k in ("left", "real", "pred")]; rng = np.random.default_rng(1); H = [rng.permutation(n) for _ in range(300)]
c = lambda a, b: float(np.corrcoef(a, b)[0, 1]); print(sys.argv[1], n, "people"); print("signal     same people: left~measured left~predicted | other half: left~measured left~predicted left~left measured~measured | true size left/measured (cross-half products) | plain size ratio")
for j, s in enumerate(SIG):
    l, r, p = L[:, j], R[:, j], P[:, j]; o = np.array([[c(l[q[: n // 2]].mean(0), r[q[n // 2:]].mean(0)), c(l[q[: n // 2]].mean(0), p[q[n // 2:]].mean(0)), c(l[q[: n // 2]].mean(0), l[q[n // 2:]].mean(0)), c(r[q[: n // 2]].mean(0), r[q[n // 2:]].mean(0)), (l[q[: n // 2]].mean(0) * l[q[n // 2:]].mean(0)).mean(), (r[q[: n // 2]].mean(0) * r[q[n // 2:]].mean(0)).mean()] for q in H]).mean(0)
    print(f"{s:10s} {c(l.mean(0), r.mean(0)):.2f} {c(l.mean(0), p.mean(0)):.2f} | {o[0]:.2f} {o[1]:.2f} {o[2]:.2f} {o[3]:.2f} | {np.sqrt(max(o[4], 0)):.4f} / {np.sqrt(o[5]):.4f} = {np.sqrt(max(o[4], 0) / o[5]):.2f} | {np.abs(l.mean(0)).mean() / np.abs(r.mean(0)).mean():.2f}")
# is there anything at the first delay that the rest of the map does not have?
i0 = int(np.argmin(np.abs(D - 1.65))); L4 = L.reshape(n, 7, 26, 22, -1); m = L4.mean((2, 3)); t = m.mean(0) / (m.std(0, ddof=1) / np.sqrt(n)); np.set_printoptions(precision=3, suppress=True, linewidth=200)
print("leftover, mean over all channels and bands, by delay; first eight delays", D[:8].round(2)); [print(f"  {s:10s} r {m.mean(0)[j][:8]}  t {t[j][:8].round(1)}") for j, s in enumerate(SIG)]
