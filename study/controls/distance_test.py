"""V4: rank correlation, inside the data sets, between the gain of whitening with the recording's own past over one common matrix and the person's distance from the training people.
    python3 distance_test.py       from ../ (jne); reads results/people.json and results/v48/distance_*.json; standard library only"""
import json, random
P = json.load(open("results/people.json"))["tests"]; D = lambda k: json.load(open(f"results/v48/distance_{k}.json")); rng = random.Random(0)
SETS = dict(neurobolt="C1a", ds003768="C3", natview="nat", ds000116="C4"); SITES1 = dict(ucl_new="ZS1_ucl", ds000116_new="ZS1_odd"); SITES2 = dict(ucl_new_two="ZS_ucl", ds000116_new_two="ZS_odd")
def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.] * len(x); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2
        i = j + 1
    n = len(x); return [(v - (n - 1) / 2) / n for v in r]                         # centred, the same spread in every set
def corr(a, b): ma, mb = sum(a) / len(a), sum(b) / len(b); s = sum((x - ma) * (y - mb) for x, y in zip(a, b)); return s / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** .5
def pooled(G): a, b = [], []; [(a.extend(ranks(g)), b.extend(ranks(d))) for g, d in G]; return corr(a, b)
def test(name, sets, x="own", y="popw", key="distance"):
    G = []
    for s, k in sets.items():
        d = D(k); g = [u - v for u, v in zip(P[s][x], P[s][y])]; assert len(g) == len(d), (s, len(g), len(d)); G.append((g, [d[u][key] for u in sorted(d)]))
    r = pooled(G); B = []
    for _ in range(10000): B.append(pooled([tuple(zip(*[(g[i], d[i]) for i in [rng.randrange(len(g)) for _ in g]])) for g, d in G]))
    B.sort(); n = 0
    for _ in range(10000): n += abs(pooled([(g, rng.sample(d, len(d))) for g, d in G])) >= abs(r) - 1e-12
    print(f"{name:42s} {x} minus {y}: n {sum(len(g) for g, _ in G)}  rho {r:+.3f} [{B[250]:+.3f}, {B[9749]:+.3f}]  p {(n + 1) / 10001:.4f}  by set " + " ".join(f"{s} {pooled([q]):+.2f}" for s, q in zip(sets, G)))
if __name__ == "__main__":
    for x, y in (("one", "popw"), ("one", "level"), ("popw", "level")):
        test("four data sets", SETS, x, y); test("new sites, trained on one set", SITES1, x, y); test("new sites, trained on two sets", SITES2, x, y)
