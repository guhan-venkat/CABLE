"""UCL set, EEG only. Where the authors' segment for a beat starts. What was removed (before minus export) against the 21-beat average of THIS
beat, of the PREVIOUS beat (aligned at the previous mark) and against nothing, by time after this mark. Prints the crossing for the
median channel and its spread over channels, and what happens when the interval between two marks is long or short.   python segment.py ID"""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np; from kernel import load
i = sys.argv[1]; n, B, X, r = load(i, .5, 35.); D = B - X; N = B.shape[1]; rr = np.diff(r); m = int(np.median(rr)); lo, hi = -round(.6 * m), round(.75 * m); w = np.arange(lo, hi); pad = 1000; Bp, Dp = (np.pad(q, ((0, 0), (pad, pad))) for q in (B, D))
def tmpl(k, off): return np.mean([Bp[:, r[q] + off + pad] for q in range(k - 10, k + 11)], 0)          # 21-beat average of beat k at latencies off
K = [k for k in range(12, len(r) - 12) if r[k - 11] + lo > 0 and r[k + 11] + hi + m < N]; e = np.zeros((3, len(B), len(w))); per = {"short": np.zeros((3, len(w))), "long": np.zeros((3, len(w)))}; q1, q3 = np.percentile(rr, [15, 85])
for k in K:
    d = Dp[:, r[k] + w + pad]; a = tmpl(k, w); p = tmpl(k - 1, w + r[k] - r[k - 1]); x = np.stack([d ** 2, (d - a) ** 2, (d - p) ** 2]); e += x
    for nm, c in (("short", rr[k - 1] <= q1), ("long", rr[k - 1] >= q3)):
        if c: per[nm] += x.mean(1)
sm = lambda y: np.apply_along_axis(lambda v: np.convolve(v, np.ones(5) / 5, "same"), -1, y); E = sm(e); t = w / 250
# best single switch point: before it the previous template, after it this one -> smallest total error
def switch(P, T): return t[int(np.argmin(np.r_[0, np.cumsum(P)][:-1] + (T.sum() - np.r_[0, np.cumsum(T)][:-1])))]
all_ = switch(E[2].sum(0), E[1].sum(0)); ch = np.array([switch(E[2, c], E[1, c]) for c in range(len(B))])
print(i, "median RR", m / 250, "| switch from the previous beat's template to this one's, s after the mark:", round(float(all_), 3), "| over channels 10-50-90 %:", np.percentile(ch, [10, 50, 90]).round(3).tolist(), "| short intervals", round(float(switch(sm(per["short"])[2], sm(per["short"])[1])), 3), "long intervals", round(float(switch(sm(per["long"])[2], sm(per["long"])[1])), 3))
j = np.arange(0, len(w), 12); s = E.sum(1); print("   time:      " + " ".join(f"{t[q]:+.2f}" for q in j)); print("   this/none: " + " ".join(f"{s[1, q] / s[0, q]:5.2f}" for q in j)); print("   prev/none: " + " ".join(f"{s[2, q] / s[0, q]:5.2f}" for q in j))
