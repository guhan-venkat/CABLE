"""UnEBOLT with some of the person's own fMRI against CABLE with the same fMRI, on the same volumes (entry 121 of the log).
    python score_une_personal.py SET UNE_DIR CABLE_DIR OUT.json [PICKS.json]
SET C1a (NeuroBOLT data) or C3 (Penn State rest). UNE_DIR: files of ../fair/gpu/une_personal.py. CABLE_DIR: files of fill.py (TASKS first, other), arm `fin`.
UnEBOLT's way of using the own data (all weights or the last layer, learning rate, steps, penalty) is chosen for every amount on the development people, on the very part that is scored, which favours UnEBOLT there.
With PICKS (the output for C1a) the ways chosen there are used. r per scan and signal, mean of 7 signals, scans averaged inside a person, then people."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
import json; from score_personal import *
set_, une, cab, out_ = sys.argv[1:5]; picks = {k: v["way"] for k, v in json.load(open(sys.argv[5])).items()} if len(sys.argv) > 5 else {}
person = lambda n: n.split("-scan")[0]; Y = {r["run"]: r["Ynb"].astype(float) for r in runs_of(set_, ["cf2"])}; U, C = {}, {}
for f in sorted(Path(une).glob("*.npz")):
    z = np.load(f)
    for k in z.files: t, n = k.rsplit("|", 1); assert n not in U.setdefault(t, {}); U[t][n] = z[k]
for f in sorted(Path(cab).glob("*.npz")):
    z = np.load(f)
    for k in z.files: a, m, arm, tag, n = k.split("|"); C.setdefault((a, int(m), arm), {})[n] = z[k]
def per(P, vol):
    """{person: r}; P: scan -> prediction on the volumes vol(scan)"""
    d = {}
    for n, p in P.items():
        if n in Y and len(vol(n)): assert np.isfinite(p).all() and len(p) == len(vol(n)); d.setdefault(person(n), []).append(corr(p.astype(float), Y[n][vol(n)]).mean())
    return {u: float(np.mean(v)) for u, v in d.items()}
part = {w: (lambda n, w=w: U[f"scored|{w}"][n].astype(int)) for w in ("first", "other")}
def cable(key, w): return per({n: p[part[w](n) - FIRST] for n, p in C.get(key, {}).items() if n in U.get(f"scored|{w}", {}) and len(part[w](n))}, part[w])
def show(a, b, us): d = np.array([a[u] - b[u] for u in us]); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan; return dict(mean=float(d.mean()), low=float(d.mean() - h), high=float(d.mean() + h), up=int((d > 0).sum()), n=len(d), p=float(flip(d)))
say = lambda s: f"{s['mean']:+.4f} [{s['low']:+.4f}, {s['high']:+.4f}] {s['up']}/{s['n']} p {s['p']:.5f}"; res = {}
for amount in ["first3", "first5", "first8", "first11", "other1"]:
    w = "first" if amount.startswith("first") else "other"; S = {t: per(U[t], part[w]) for t in U if t.split("|")[0] == amount}; S = {t: s for t, s in S.items() if s}
    if not S: continue
    m = int(amount[5:]); pu, pc, cc = per(U[f"pop|{w}"], part[w]), cable(("pop", 0, "full"), w), cable((w, m, "fin"), w); all_ = sorted(set.intersection(*[set(s) for s in S.values()], set(cc), set(pc), set(pu))); dev = [u for u in all_ if u not in HELD]
    way = picks[amount] if picks else max(S, key=lambda t: np.mean([S[t][u] for u in dev])); best = S[way]; mean = lambda d, us: float(np.mean([d[u] for u in us]))
    res[amount] = dict(way=way, people=all_, r={n: [d[u] for u in all_] for n, d in (("unebolt", pu), ("unebolt_own", best), ("cable", pc), ("cable_own", cc))}, ways={t: mean(s, all_) for t, s in S.items()})
    for who, us in (("all", all_), ("development", dev), ("kept aside", [u for u in all_ if u in HELD])) if set_ == "C1a" else (("all", all_),):
        if len(us) < 2: continue
        q = res[amount][who] = dict(unebolt_gain=show(best, pu, us), cable_gain=show(cc, pc, us), without=show(pc, pu, us), own=show(cc, best, us)); print(f"{amount} {who}, {len(us)} people | UnEBOLT {mean(pu, us):.4f} -> {mean(best, us):.4f} ({way.split('|', 1)[1]}) gain {say(q['unebolt_gain'])} | CABLE {mean(pc, us):.4f} -> {mean(cc, us):.4f} gain {say(q['cable_gain'])}\n     CABLE minus UnEBOLT: without own fMRI {say(q['without'])} | both with it {say(q['own'])}")
    b = max(S, key=lambda t: mean(S[t], all_)); print(f"     best way over all people {b}: {mean(S[b], all_):.4f}")
json.dump(res, open(out_, "w"))
