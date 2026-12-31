"""One or two arms of a score_heart.py file against the published heart-rate curve, person by person (t interval, two-sided sign flip).
    python against_curve.py HEART.json CURVES.json [OUT.json]"""
import json, math, random, sys
T = {15: 2.1314, 16: 2.1199, 21: 2.0796, 31: 2.0395}
def ci(v): n = len(v); m = sum(v) / n; h = T[n - 1] * math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n); return dict(mean=round(m, 4), low=round(m - h, 4), high=round(m + h, 4), up=sum(x > 0 for x in v), n=n)
def flip(v, N=100000): r = random.Random(0); m = abs(sum(v)); return (1 + sum(abs(sum(x if r.random() < .5 else -x for x in v)) >= m - 1e-12 for _ in range(N))) / (N + 1)
if __name__ == "__main__":
    P = next(iter(json.load(open(sys.argv[1])).values()))["people"]; c = json.load(open(sys.argv[2])); C = {u.split(":")[-1]: sum(x) / len(x) for u, x in zip(c["people"], c["r"]["kassinopoulos2019"])}; u = sorted(P); out = {"curve": round(sum(C[x.split(":")[-1]] for x in u) / len(u), 4)}
    for j, name in enumerate(("EEG minus curve", "EEG and heart minus curve")): d = [P[x][j] - C[x.split(":")[-1]] for x in u]; out[name] = ci(d) | dict(p=round(flip(d), 5)); print(name, out[name])
    if len(sys.argv) > 3: json.dump(out, open(sys.argv[3], "w"))
