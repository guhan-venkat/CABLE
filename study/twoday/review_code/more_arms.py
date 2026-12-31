"""More arms with the rebuilt model.   python more_arms.py MEMBER   -> /data/rev/out/arms_{m}.npz
 minutes k = 5, 10, 20 of the other day, picked in other ways than 'the first k minutes in the order of recording' (which start with the checkerboard):
   firstK (as locked), spreadK (the same share from the start of every run), restK (rest run first, then the others in order), lateK (runs in reverse order), nockK (order of recording, checkerboard left out), rndK-a..d (runs in random order)
 same day against other day with the same kind of stimulus: known and test runs are films only, as many volumes on both sides (fsame, fother);  drop: equal volumes by leaving out whole runs or the END of one run instead of cutting every run (dsame, dother)"""
import sys, time, json, re, numpy as np
from engine import *
m = sys.argv[1]; Z = np.load(f"/data/rev/Z/{m}.npz"); t0 = time.time(); P = {}; start = {}
for r in json.load(open("/data/list/inventory.json")):
    if r.get("segs"): start[f"nat{r['sub'][4:]}-scan{int(r['ses'][4:])}-" + re.sub(r"_run-0?(\d+)", r"-\1", r["task"])] = r["segs"][0]
isfilm = lambda r: task(r) not in ("rest", "checker", "inscapes"); n_ = lambda r: len(Y0[r]); order = lambda K: sorted(K, key=lambda j: start[j])
def fill(K, vols):
    L, left = [], vols
    for j in K:
        if left >= 10: L.append((j, min(left, n_(j)))); left -= L[-1][1]
    return L
if __name__ == "__main__":
    for k in range(6):
        F = Fold(Z, k)
        for q in sorted(F.out):
            for d in (1, 0):
                T, O = day_of(q, d), day_of(q, 1 - d); cache = {}
                for i in T:
                    K = [j for j in O if ok_pair(i, j)]; H = [j for j in T if ok_pair(i, j)]; P[f"pop|{i}"] = F.G[i] @ F.w
                    if not K: continue
                    A = {"day": [(j, None) for j in K]}
                    for mi in (5, 10, 20):
                        v = int(round(mi * 60 / 2.1)); A[f"first{mi}"] = fill(order(K), v); f = min(1, v / sum(map(n_, K))); A[f"spread{mi}"] = [(j, max(10, int(round(n_(j) * f)))) for j in K]; A[f"rest{mi}"] = fill([j for j in K if task(j) == "rest"] + [j for j in order(K) if task(j) != "rest"], v); A[f"late{mi}"] = fill(order(K)[::-1], v); A[f"nock{mi}"] = fill([j for j in order(K) if task(j) != "checker"], v) or A[f"first{mi}"]
                        for a in "abcd": A[f"rnd{mi}-{a}"] = fill(list(np.random.default_rng([ord(a), mi, int(q[3:]), d]).permutation(K)), v)
                    if isfilm(i):
                        fs, fo = [j for j in H if isfilm(j)], [j for j in K if isfilm(j)]
                        if fs and fo: a, b = sum(map(n_, fs)), sum(map(n_, fo)); f = min(a, b); A["fsame"] = [(j, int(round(n_(j) * f / a))) for j in fs]; A["fother"] = [(j, int(round(n_(j) * f / b))) for j in fo]
                    if H: a, b = sum(map(n_, H)), sum(map(n_, K)); f = min(a, b); A["dsame"] = fill(order(H), f); A["dother"] = fill(order(K), f); A["sameall"] = [(j, None) for j in H]
                    for a, L in A.items():
                        key = tuple((j, None if n is None or n >= n_(j) else n) for j, n in L)
                        if key not in cache: cache[key] = F.weights([F.stat(j, n) for j, n in key])
                        P[f"{a}|{i}"] = F.G[i] @ cache[key]
                F.forget()
        print(m, "fold", k, round(time.time() - t0), "s", flush=True)
    np.savez(f"/data/rev/out/arms_{m}.npz", **{k: v.astype(np.float32) for k, v in P.items()}); print("DONE", flush=True)
