import numpy as np, json, itertools, collections
U = json.load(open("/data/code2/jne/twoday/runs_used.json")); days = U["days"]; P = sorted(days); T = "/data/nat/model/cal/parts/nat%d__m%02d.npz"
who, ses = lambda r: r.split("-scan")[0], lambda r: int(r.split("-scan")[1][0])
files = {(k, m): np.load(T % (k, m)) for k in range(6) for m in range(1, 13)}
def r7(p, y): p, y = p - p.mean(0), y - y.mean(0); return ((p * y).sum(0) / np.sqrt((p ** 2).sum(0) * (y ** 2).sum(0))).mean()
R = collections.defaultdict(list)
for k in range(6):
    for key in files[k, 1].files:
        arm, run = key.split("|"); q = who(run)
        if arm in ("pop", "day") and f"day|{run}" in files[k, 1].files:
            y = np.load(f"/data/nat/cache3/{run}.npz")["Ynb"][12:]; R[arm, days[q].index(ses(run)), q].append(r7(np.mean([files[k, m][key].astype(float) for m in range(1, 13)], 0), y))
S = np.array(list(itertools.product((1, -1), repeat=len(P))))
for d in (1, 0):
    a, b = (np.array([np.mean(R[arm, d, q]) for q in P]) for arm in ("pop", "day")); g = b - a; h = 2.1314 * g.std(ddof=1) / 4
    print(f"day {d + 1} predicted: {a.mean():.4f} -> {b.mean():.4f}, {g.mean():+.4f} [{g.mean() - h:+.4f}, {g.mean() + h:+.4f}], p {(abs(S @ g) >= abs(g.sum()) - 1e-12).mean():.5f}, better {(g > 0).sum()}/16, runs {sum(len(R['day', d, q]) for q in P)}")
