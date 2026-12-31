"""Do the saved predictions come from the training people and the known runs that the protocol names? Every arm is predicted again with my code and my list of known runs, then compared with the saved file.
python rebuild.py MEMBER [folds]"""
import sys, json, time, numpy as np, engine as E
from engine import *
m = sys.argv[1]; Z = np.load(f"/data/rev/Z/{m}.npz"); ks = [int(x) for x in sys.argv[2]] if len(sys.argv) > 2 else range(6); t0 = time.time(); start = {}
for r in json.load(open("/data/list/inventory.json")):
    if r.get("segs"): import re; start[f"nat{r['sub'][4:]}-scan{int(r['ses'][4:])}-" + re.sub(r"_run-0?(\d+)", r"-\1", r["task"])] = r["segs"][0]
worst, diff, P = {}, {}, {}; nk = {}
for k in ks:
    F = Fold(Z, k); S = np.load(f"/data/nat/model/cal/parts/nat{k}__{m}.npz"); people = sorted(F.out)
    def put(arm, i, p):
        q = S[f"{arm}|{i}"].astype(float); worst.setdefault(arm, []).append(float(np.min([np.corrcoef(p[:, j], q[:, j])[0, 1] for j in range(7)]))); diff.setdefault(arm, []).append(float(np.abs(p - q).max() / q.std())); P[f"{arm}|{i}"] = p
    for q in people:
        for d in (1, 0):
            T, O = day_of(q, d), day_of(q, 1 - d); q2 = people[(people.index(q) + 1) % len(people)]; cache = {}
            for i in T:
                put("pop", i, F.G[i] @ F.w); K = [j for j in O if ok_pair(i, j)]; H = [j for j in T if ok_pair(i, j)]; W = [j for j in day_of(q2, 1 - d) if ok_pair(i, j)]; nk.setdefault("day", []).append(sum(len(Y0[j]) for j in K) * 2.1 / 60)
                def go(arm, key, stats, own=None):
                    if (arm, key) not in cache: cache[arm, key] = F.weights(stats(), own=own)
                    put(arm, i, F.G[i] @ cache[arm, key])
                if K:
                    go("day", tuple(K), lambda: [F.stat(j) for j in K]); go("shift", tuple(K), lambda: [F.stat(j, turn=True) for j in K]); go("own", tuple(K), lambda: [F.stat(j) for j in K], 3e-3)
                    for mi in (5, 10, 20):
                        left, L = int(round(mi * 60 / 2.1)), []
                        for j in sorted(K, key=lambda j: start[j]):
                            if left >= 10: L.append((j, min(left, len(Y0[j])))); left -= L[-1][1]
                        go(f"day{mi}", tuple(K), lambda: [F.stat(j, n) for j, n in L])
                    if FILM[task(i)] is None and any(task(j) == "rest" for j in K): R_ = [j for j in K if task(j) == "rest"]; go("rest", tuple(R_), lambda: [F.stat(j) for j in R_])
                if W: go("sham", tuple(W), lambda: [F.stat(j) for j in W])
                if K and H:
                    a, b = sum(len(Y0[j]) for j in H), sum(len(Y0[j]) for j in K); f = min(a, b); go("same", (tuple(H), tuple(K)), lambda: [F.stat(j, int(round(len(Y0[j]) * f / a))) for j in H]); go("daym", (tuple(H), tuple(K)), lambda: [F.stat(j, int(round(len(Y0[j]) * f / b))) for j in K])
        F.forget()
    print(m, "fold", k, people, round(time.time() - t0), "s", {a: (round(min(v), 7), round(max(diff[a]), 5)) for a, v in worst.items()}, flush=True)
print(f"{m}: lowest r between my prediction and the saved one over runs and signals, and largest difference in SD of the prediction"); [print(f"  {a:6s} {len(v):4d} runs   1 - r <= {1 - min(v):.1e}   largest difference {max(diff[a]):.1e} SD") for a, v in worst.items()]
print("minutes known on day 2 tests", round(float(np.mean(nk['day'])), 1), "min", round(min(nk['day']), 1), "max", round(max(nk['day']), 1))
out = {}
for d in (1, 0):
    for a in ("day", "sham", "shift", "same", "daym", "own", "day5", "day10", "day20"):
        x = [np.mean([r7(P[f"{a}|{i}"], Y0[i]) - r7(P[f"pop|{i}"], Y0[i]) for i in day_of(q, d) if f"{a}|{i}" in P]) for q in TESTED if FOLD[q] in ks]
        if len(x) > 2: print(f"  day {d + 1} {a:6s} - pop {line(x)}")
np.savez(f"/data/rev/out/rebuild_{m}.npz", **P)
