"""Numbers the report does not give.   python extra.py maps_SET.npz
1. The known relations with the global signal, the heart (body arm), and both taken out.   2. Where in delay the significant leftover cells lie.   3. How well a model map fits the measured map of its own signal against the maps of the other signals, arm by arm."""
import sys
import numpy as np
from scipy.stats import t as T
z = np.load(sys.argv[1]); SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; D = z["delay"]; n = len(z["people"]); P = [6, 7, 8, 9, 14, 15, 19, 20, 21]; tq = T.ppf(.975, n - 1)
def lim(t, q=.05): p = np.sort(2 * T.sf(np.abs(t).ravel(), n - 1)); k = np.nonzero(p <= q * np.arange(1, p.size + 1) / p.size)[0]; return T.isf(p[k[-1]] / 2, n - 1) - 1e-9 if len(k) else np.inf
tv = lambda M: M.mean(0) / (M.std(0, ddof=1) / np.sqrt(n)); ci = lambda v: (np.tanh(v.mean()), v.mean() - tq * v.std(ddof=1) / np.sqrt(n), v.mean() + tq * v.std(ddof=1) / np.sqrt(n), int((np.sign(v) == np.sign(v.mean())).sum()))
print(sys.argv[1], n, "people; delays", D[:2].round(2), "...", D[-1].round(2)); W = dict(early=[1, 2, 3, 4], late=[5, 6, 7, 8]); BA = dict(alpha=[4, 5], beta=[8, 9, 10], theta=[1, 2], delta=[0])
print("\n1. posterior means [95% interval], people with the sign")
for a in [k for k in z.files if "|" in k and k.split("|")[1] in ("real", "real_in", "pred_in", "pred") and k.split("|")[0] in ("raw", "body", "heart", "rel")]:
    M = z[a].astype(np.float64); line = []
    for b, w, s in (("alpha", "late", 0), ("beta", "late", 0), ("alpha", "early", 5), ("beta", "early", 5), ("theta", "early", 6), ("delta", "early", 6)):
        if not np.isfinite(M[:, s]).all(): continue
        r, lo, hi, k = ci(M[:, s][:, P][:, :, BA[b]][:, :, :, W[w]].mean((1, 2, 3))); line.append(f"{b}-{SIG[s]} {w} {r:+.3f} [{lo:+.3f},{hi:+.3f}] {k}")
    print(f"  {a:13s}", " | ".join(line))
print("\n2. significant leftover cells (measured minus predicted) by delay")
M = z["raw|left"].astype(np.float64); tot = np.zeros(len(D))
for j, s in enumerate(SIG):
    t = tv(M[:, j]); c = lim(t); h = (np.abs(t) >= c).sum((0, 1)) if np.isfinite(c) else np.zeros(len(D), int); tot += h; m1 = M[:, j][..., 1:]; t1 = tv(m1); c1 = lim(t1); print(f"  {s:10s} all {int(h.sum()):4d}, at 1.65 s {int(h[0]):4d}, 2.45 s {int(h[1]):4d}, 3.25 s {int(h[2]):4d}, later {int(h[3:].sum()):4d} | tested without the 1.65 s column: {int((np.abs(t1) >= c1).sum()) if np.isfinite(c1) else 0}")
print("  sum over signals by delay", dict(zip(D.round(2).tolist(), tot.astype(int).tolist())))
print("\n3. r of model map i with measured map j; own (diagonal) and largest other, and the number of signals that fit their own best")
for pa, ra, sig in (("raw|pred", "raw|real", 7), ("raw|pred_in", "raw|real_in", 6), ("rel|pred", "rel|real", 7), ("body|pred", "body|real", 7), ("body|pred_in", "body|real_in", 6)):
    if pa not in z.files or ra not in z.files: continue
    A, B = [z[k].astype(np.float64).mean(0)[:sig].reshape(sig, -1) for k in (pa, ra)]
    if not (np.isfinite(A).all() and np.isfinite(B).all()): print("  ", pa, "has empty maps"); continue
    C = np.corrcoef(np.r_[A, B])[:sig, sig:]; o = np.where(np.eye(sig, dtype=bool), -2, C); print(f"  {pa:13s} own {np.diag(C).round(2)} largest other {o.max(1).round(2)} own best {int((C.argmax(1) == np.arange(sig)).sum())}/{sig}")
