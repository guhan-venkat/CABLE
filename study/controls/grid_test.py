"""V2: whitening (none, one matrix per band from the training people, the recording's own past) by scaling (mean and SD of the training people, of the recording so far), single linear model.
    python3 grid_test.py       from ../ (jne); reads results/v2/*.json and results/people.json; standard library only; writes results/v2/summary.json"""
import json, math
P = json.load(open("results/people.json"))["tests"]; L = lambda k: json.load(open(f"results/v2/{k}.json"))["r"]
SETS = dict(neurobolt="C1a", ds003768="C3", natview="NAT", ds000116="C4"); ONE = dict(ucl_new="ZS1_ucl", ds000116_new="ZS1_odd"); TWO = dict(ucl_new_two="ZS_ucl", ds000116_new_two="ZS_odd")
CELL = {("none", "training"): "rawhp", ("none", "own"): "level", ("common", "training"): "popwfix", ("common", "own"): "popw", ("own", "training"): "fixed", ("own", "own"): "own"}
m = lambda v: sum(v) / len(v)
def tq(n):                                                    # 97.5% point of Student's t, by bisection on the numerically integrated density
    c = math.exp(math.lgamma((n + 1) / 2) - math.lgamma(n / 2)) / math.sqrt(n * math.pi); f = lambda x: c * (1 + x * x / n) ** (-(n + 1) / 2)
    def F(x): k = 2000; h = x / k; return h / 3 * (f(0) + f(x) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, k)))
    a, b = 1.5, 13.
    for _ in range(60):
        q = (a + b) / 2; a, b = (q, b) if F(q) < .475 else (a, q)
    return a
Q = {}
def st(v): n = len(v); q = Q.setdefault(n - 1, tq(n - 1)); x = m(v); s = q * math.sqrt(sum((i - x) ** 2 for i in v) / (n - 1) / n); return [round(x, 5), round(x - s, 5), round(x + s, 5), sum(i > 0 for i in v), n]
sh = lambda s: f"{s[0]:+.4f} [{s[1]:+.4f}, {s[2]:+.4f}] {s[3]}/{s[4]}"
def cells(sets): D = {s: L(k) for s, k in sets.items()}; return {a: [m(p) for s in sets for p in D[s][a]] for a in ("raw", "rawhp", "level", "popwfix", "popw", "fixed", "own")}
def best(sets):                                               # the best network of each set by its mean, picked after the scores
    o, who = [], {}
    for s in sets: nets = {k: P[s][k] for k in ("mel", "siren", "sparcnet", "unebolt") if k in P[s]}; b = max(nets, key=lambda k: m(nets[k])); who[s] = b; o += nets[b]
    return o, who
OUT = {}
def report(name, sets):
    A = cells(sets); B, who = best(sets); d = lambda x, y: [i - j for i, j in zip(x, y)]; av = lambda *x: [m(i) for i in zip(*x)]; R = {}
    print(f"== {name}: {len(A['own'])} people; best network {who}"); print("   mean r " + "  ".join(f"{a} {m(v):.4f}" for a, v in A.items()) + f"  best network {m(B):.4f}")
    w = {k: av(A[CELL[k, "training"]], A[CELL[k, "own"]]) for k in ("none", "common", "own")}
    R["whitening, common minus none"] = st(d(w["common"], w["none"])); R["whitening, own past minus common"] = st(d(w["own"], w["common"])); R["whitening, own past minus none"] = st(d(w["own"], w["none"]))
    R["scaling, own past minus training people"] = st(d(av(*[A[CELL[k, "own"]] for k in w]), av(*[A[CELL[k, "training"]] for k in w])))
    for k in ("none", "common", "own"): R[f"scaling, own past minus training people, whitening {k}"] = st(d(A[CELL[k, "own"]], A[CELL[k, "training"]]))
    for s in ("training", "own"):
        for x, y in (("common", "none"), ("own", "common"), ("own", "none")): R[f"whitening, {x} minus {y}, scaling {s}"] = st(d(A[CELL[x, s]], A[CELL[y, s]]))
    for a in A: R[f"{a} minus best network"] = st(d(A[a], B))
    for a in A:
        if a != "own": R[f"own minus {a}"] = st(d(A["own"], A[a]))
    for k, v in R.items(): print(f"   {k:62s} {sh(v)}")
    OUT[name] = dict(people=len(B), best=who, mean={a: round(m(v), 5) for a, v in A.items()}, best_mean=round(m(B), 5), tests=R)
report("four data sets", SETS); report("new sites, one training set", ONE); report("new sites, two training sets", TWO)
for s, k in {**SETS, **ONE, **TWO}.items(): report(s, {s: k})
json.dump(OUT, open("results/v2/summary.json", "w"), indent=1)
