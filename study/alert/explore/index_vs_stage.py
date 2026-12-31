"""Does the EEG alertness index order people the way hand-scored sleep stages do? ds003768 rest, 33 people.

Reads one EEG array (v26_cf2) of the cached files and the public stage files. It reads no fMRI and computes no relation between EEG and fMRI.
Written apart from coupling.py; part 0 compares the two versions of the index.    OMP_NUM_THREADS=1 python index_vs_stage.py"""
import collections, glob, re, sys
from statistics import NormalDist
import numpy as np
from scipy.stats import rankdata, spearmanr

POST = [6, 7, 8, 9, 14, 15, 19, 20, 21]; STEP = .8; rng = np.random.default_rng(1)

def filled(x):                                                 # gaps take the last good row
    x = x.astype(float).reshape(len(x), 26, 22); bad = ~np.isfinite(x).all((1, 2)); last = x[np.argmin(bad)].copy()
    for i in range(len(x)):
        if bad[i]: x[i] = last
        else: last = x[i]
    return x
def index(P): return P[:, POST, 4:6].mean((1, 2)) - P[:, POST, 1:3].mean((1, 2))        # 9-13 Hz minus 3-7 Hz, log power, back of the head
def hz(P, lo, hi, ch=slice(None)): return P[:, ch][:, :, (lo - 1) // 2:(hi - 1) // 2].mean((1, 2))      # bins are 2 Hz wide from 1 Hz
OTHER = {"alpha above its neighbours (no theta below 5 Hz)": lambda P: hz(P, 9, 13, POST) - .5 * hz(P, 5, 9, POST) - .5 * hz(P, 13, 17, POST), "alpha alone": lambda P: hz(P, 9, 13, POST),
         "minus theta, all channels (no alpha)": lambda P: -hz(P, 3, 7), "minus delta, all channels": lambda P: -hz(P, 1, 3), "beta minus theta, all channels (no alpha)": lambda P: hz(P, 15, 25) - hz(P, 3, 7)}
def rho(a, b): return float(spearmanr(a, b)[0])
def interval(a, b, n=5000): k = np.random.default_rng(1).integers(0, len(a), (n, len(a))); return np.nanpercentile([rho(a[i], b[i]) for i in k], [2.5, 97.5]).round(2).tolist()
def auc(low, high): r = rankdata(np.r_[high, low]); return (r[:len(high)].sum() - len(high) * (len(high) + 1) / 2) / len(high) / len(low)

stage = {}
for p in glob.glob("/data/stages/*.tsv"):
    who = re.search(r"sub-(\d+)", p)[1]
    for line in open(p).read().splitlines()[1:]:
        f = line.split(); j = [i for i, z in enumerate(f) if z.startswith("task-")]
        if j: stage[who, f[j[0]], int(float(f[j[0] + 1]))] = " ".join(f[j[0] + 2:])

epochs, scans, theirs = [], collections.defaultdict(dict), collections.defaultdict(dict); more, more_scans = {k: [] for k in OTHER}, {k: collections.defaultdict(list) for k in OTHER}
sys.path.insert(0, "/data/code/alert")
try: from coupling import hold, band, causal_mean, POST as POST2
except ImportError: hold = None
for p in sorted(glob.glob("/data/evidence/bridge009/ds003768/cache3/*.npz")):
    who, run = re.search(r"sub-(\d+)-run(\d+)", p).groups(); raw = np.load(p)["v26_cf2"]; P = filled(raw); v = index(P); O = {k: g(P) for k, g in OTHER.items()}; t = (np.arange(len(v)) + .5) * STEP
    scans[who][int(run)] = v[t > 25].mean()
    for k in OTHER: more_scans[k][who].append(O[k][t > 25].mean())
    if hold: Q = hold(raw); theirs[who][int(run)] = causal_mean(band(Q, 9, 13, POST2) - band(Q, 3, 7, POST2), 5.)[t > 25].mean()
    for k in range(0, int(len(v) * STEP // 30) * 30, 30):
        s = stage.get((who, f"task-rest_run-{run}", k))
        if s in ("W", "1", "2", "3"): epochs.append((who, int(run), "W123".index(s), v[(t >= k) & (t < k + 30)].mean())); [more[m].append(O[m][(t >= k) & (t < k + 30)].mean()) for m in OTHER]
who, run, st, v = (np.array(x) for x in zip(*epochs)); asleep = st > 0; U = sorted(scans)
A = np.array([np.mean(list(scans[u].values())) for u in U]); F = np.array([asleep[who == u].mean() for u in U])
print(len(epochs), "epochs of 30 s with a certain stage,", len(U), "people,", sum(len(x) for x in scans.values()), "scans; W N1 N2 N3", np.bincount(st, minlength=4).tolist())
if hold: B = np.array([np.mean(list(theirs[u].values())) for u in U]); print("0. same index as coupling.py: r over people %.5f; their version against share asleep rho %.2f" % (np.corrcoef(A, B)[0, 1], rho(B, F)))
print("1. share of time asleep: mean %.2f, sd %.2f, from %.2f to %.2f; never asleep %d, always asleep %d" % (F.mean(), F.std(ddof=1), F.min(), F.max(), (F == 0).sum(), (F == 1).sum()))
r1 = rho(A, F); print("2. people, mean index against share asleep: rho %.2f" % r1, interval(A, F))
both = [u for u in U if min(asleep[who == u].sum(), (~asleep[who == u]).sum()) >= 5]
print("3. telling sleep from wake with the index: AUC %.2f over all epochs, %.2f inside a person (%d people with both)" % (auc(-v[~asleep], -v[asleep]), np.mean([auc(-v[(who == u) & ~asleep], -v[(who == u) & asleep]) for u in both]), len(both)))
awake = {u: v[(who == u) & ~asleep] for u in U}; w = [u for u in U if len(awake[u]) >= 5]; wm = np.array([awake[u].mean() for u in w]); fall = np.array([awake[u].mean() - v[(who == u) & asleep].mean() for u in both])
print("4. scored wake only: the index differs between people by sd %.2f (%d people); inside a person it falls from wake to sleep by %.2f on average (in %d of %d)" % (wm.std(ddof=1), len(w), fall.mean(), (fall > 0).sum(), len(both)))
place = rankdata(-A).astype(int); few = np.where(F <= .05)[0]; most = np.where(F >= .8)[0]
print("5. place on the index, 1 = most alert of %d, with share asleep. Asleep 5%% or less:" % len(U), sorted((int(place[i]), round(float(F[i]), 2)) for i in few), "| asleep 80% or more:", sorted((int(place[i]), round(float(F[i]), 2)) for i in most))
f = {(u, r): asleep[(who == u) & (run == r)].mean() for u in U for r in (1, 2) if ((who == u) & (run == r)).any()}; two = [u for u in U if len(scans[u]) == 2 and (u, 1) in f and (u, 2) in f]
a = np.array([[scans[u][1], scans[u][2]] for u in two]); s = np.array([[f[u, 1], f[u, 2]] for u in two])
print("6. first scan against second (%d people): index r %.2f, share asleep r %.2f; change in index against change in share asleep r %.2f" % (len(two), np.corrcoef(a.T)[0, 1], np.corrcoef(s.T)[0, 1], np.corrcoef(a[:, 1] - a[:, 0], s[:, 1] - s[:, 0])[0, 1]))
made = np.array([(-1. * asleep[who == u] + rng.normal(0, 1., (who == u).sum())).mean() for u in U]); print("7. known answers: an index made from the stages plus noise rho %.2f; people shuffled rho %.2f" % (rho(made, F), np.mean([rho(rng.permutation(A), F) for _ in range(1000)])))
# What test A1 could be expected to find if the sleep-wake change (PROTOCOL.md: +.119 [.025, .210], 21 people) were all there is.
effect, se = .119, (.210 - .025) / 2 / 1.96; noise = se * 21 ** .5 / 2; d = effect * F.std(ddof=1); perfect = d / (d * d + noise * noise) ** .5; power = lambda r: 1 - NormalDist().cdf(1.645 - np.arctanh(r) / (1.03 / 30 ** .5))
print("8. rough sums: noise in one person's coupling %.3f; expected rho between people -%.2f with a perfect measure (chance of p < .05 %.0f%%), -%.2f with this index (%.0f%%)" % (noise, perfect, 100 * power(perfect), perfect * abs(r1), 100 * power(perfect * abs(r1))))
print("9. other simple EEG measures, same people: rho with share asleep over people | spread of awake people / fall from wake to sleep inside a person | AUC inside a person")
for name, x, a in [("the index", v, A)] + [(k, np.array(more[k]), np.array([np.mean(more_scans[k][u]) for u in U])) for k in OTHER]:
    ws = np.std([x[(who == u) & ~asleep].mean() for u in w], ddof=1); fl = np.mean([x[(who == u) & ~asleep].mean() - x[(who == u) & asleep].mean() for u in both]); q = np.mean([auc(-x[(who == u) & ~asleep], -x[(who == u) & asleep]) for u in both])
    print("   %-50s rho %.2f %s | %.2f / %.2f | %.2f" % (name, rho(a, F), interval(a, F), ws, fl, q))
