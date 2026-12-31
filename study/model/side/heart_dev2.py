"""Exploration, development people only: other descriptions of the heartbeat than heart rate over four beats and the spread over 12 s; longer delays.
    python heart_dev2.py SET cable=cable:DIR        same folds, fits and stacking as ../heart_dev.py; every line is compared with the present description on the same people"""
import sys; sys.path[:0] = ["/data/code/model18"]
src = open("/data/code/model18/heart_dev.py").read(); exec(compile(src[:src.index("C = M[next(iter(M))]")], "heart_dev", "exec"))
NEW = ("rate, 1 beat", "rate, 12 s", "RMSSD, 12 s", "SD, 30 s", "RMSSD, 30 s", "range, 10 s", "rate, 30 s")
def more(r):
    n = len(r["valid"]); t, _ = beats(r); rr = np.diff(t); ok = (rr > .4) & (rr < 1.8); near = np.r_[False, ok[1:] & ok[:-1]]; d = np.r_[0, np.diff(rr)]; t, rr, d, near = t[1:][ok] + DEAD, rr[ok], d[ok], near[ok]; x = np.full((n, 7), np.nan)
    for k in range(n):
        b = (k + 1) * .8; q = (t > b - 12) & (t <= b); w = (t > b - 30) & (t <= b); e = (t > b - 10) & (t <= b)
        if q.sum() >= 4 and e.sum() >= 3: x[k] = 60 / rr[q][-1], 60 / rr[q].mean(), np.log(np.sqrt((d[q & near] ** 2).mean() if (q & near).any() else np.nan) + .005), np.log(rr[w].std() + .005), np.log(np.sqrt((d[w & near] ** 2).mean() if (w & near).any() else np.nan) + .005), np.log(np.ptp(rr[e]) + .01), 60 / rr[w].mean()
    ok = np.isfinite(x).all(1); return x[np.maximum.accumulate(np.where(ok, np.arange(n), np.argmax(ok)))]
HR = [np.c_[h[:, :2], more(q)] for h, q in zip(HR, runs)]; C = M["cable"]; c = r(C); L0, S0 = CFG["L"], CFG["lagsd"]; ref = None
print(set_, len(runs), "runs", len(U), "people | cable", ci(c))
def line(name, cols, L=30, sd=1.5):
    global ref; CFG["L"], CFG["lagsd"] = L, sd; P = fit(cols); CFG["L"], CFG["lagsd"] = L0, S0; a, t = r(P), r(stack(C, P)); ref = (a, t) if ref is None else ref
    print(f"{name:46s} alone {a.mean():.4f} (now {ci(a - ref[0])}) | with cable {t.mean():.4f} (now {ci(t - ref[1])})", flush=True)
line("now: rate 4 beats + SD 12 s, 24 s", (0, 1)); line("rate only", (0,))
for L, s in ((45, 1.5), (60, 1.5), (30, 3.), (45, 3.), (60, 3.)): line(f"now, delays to {L*.8:.0f} s, width {s}", (0, 1), L, s)
for i, nm in enumerate(NEW): line("now + " + nm, (0, 1, 2 + i))
line("rate 1 beat + SD 12 s", (2, 1)); line("rate 4 + RMSSD 12", (0, 4)); line("rate 4 + RMSSD 30", (0, 6)); line("rate 4 + SD 12 + SD 30 + RMSSD 12", (0, 1, 5, 4)); line("all nine", tuple(range(9))); line("all nine, delays to 36 s", tuple(range(9)), 45)
