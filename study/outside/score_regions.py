"""Scores of ADDENDUM_outside.md, tests A1 and A2.   python score_regions.py FITDIR OUT.json"""
import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
FOUR = ["Occipital pole", "Inferior occipital gyrus", "Calcarine cortex posterior", "Descending occipital gyrus"]
L = [np.load(f) for f in sorted(Path(sys.argv[1]).glob("R_f?.npz"))]; assert len(L) == 6; names = [str(n) for n in L[0]["names"]]; ix = [names.index(n) for n in FOUR]; rec, run = [np.concatenate([z[k] for z in L]).astype(str) for k in ("pair_rec", "pair_run")]; R0, R = np.concatenate([z["r0"] for z in L]), np.concatenate([z["r"] for z in L], 1)
add = lambda x: np.concatenate([x[..., ix], x[..., ix].mean(-1, keepdims=True)], -1); lab = FOUR + ["mean of four"]; X0, X = add(R0), add(R); o = {"scores": {}, "differences": {}, "all regions": {}}
D = {(v, k): {(r, n): X0[i] for i, (r, n) in enumerate(zip(rec, run)) if S.kind(r) == k and S.version(r) == v} for v in ("", "n") for k in ("out", "off", "on")}
def agg(keep, x): P = {}; [P.setdefault(S.person(r), []).append(i) for i, r in enumerate(rec) if keep(r)]; return np.mean([x[:, v].mean(1) for v in P.values()], 0)
for (v, k), q in D.items():
    P = S.by_person(q); keep = lambda r: S.kind(r) == k and S.version(r) == v; ob, nu = agg(keep, X0[None])[0], agg(keep, X); o["scores"][("plain " if not v else "notch ") + k] = {n: dict(S.group([p[j] for p in P.values()]), p_shuffled=round(float((1 + (np.abs(nu[:, j]) >= abs(ob[j])).sum()) / (1 + len(nu))), 5), null_mean=round(float(nu[:, j].mean()), 3), null_sd=round(float(nu[:, j].std()), 3)) for j, n in enumerate(lab)}
    M = S.by_person({(r, n): R0[i] for i, (r, n) in enumerate(zip(rec, run)) if keep(r)}); o["all regions"][("plain " if not v else "notch ") + k] = dict(zip(names, np.round(np.mean(list(M.values()), 0), 3).tolist()))
key = lambda q: {(S.person(r), S.session(r), n): v for (r, n), v in q.items()}
for v in ("", "n"):
    for a, b in (("out", "on"), ("out", "off"), ("off", "on")): A, B = key(D[v, a]), key(D[v, b]); P = S.by_person({(f"{p}-scan{s}-x", n): A[p, s, n] - B[p, s, n] for p, s, n in A if (p, s, n) in B}); o["differences"][f"{'plain' if not v else 'notch'} {a} minus {b}"] = {n: S.group([p[j] for p in P.values()]) for j, n in enumerate(lab)}
for k in ("out", "off", "on"): A, B = key(D["n", k]), key(D["", k]); P = S.by_person({(f"{p}-scan{s}-x", n): A[p, s, n] - B[p, s, n] for p, s, n in A}); o["differences"][f"notch minus plain, {k}"] = {n: S.group([p[j] for p in P.values()]) for j, n in enumerate(lab)}
T = {n: S.truth(n)[0] for n in S.CHK}; o["day against day"] = {n: S.group([p[j] for p in S.by_person({(a, b): add(S.corr(T[a], T[b])) for a in S.CHK for b in S.CHK if S.person(a) == S.person(b) and a < b}).values()]) for j, n in enumerate(lab)}
json.dump(o, open(sys.argv[2], "w"), indent=1); f = lambda q: f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] p {q['p']:.4f} n {q['n']} above {q['above']}"
for n, q in o["scores"].items(): print(n, "|", " | ".join(f"{m}: {f(v)} shuffled p {v['p_shuffled']:.4f} (null {v['null_mean']:+.3f} sd {v['null_sd']:.3f})" for m, v in q.items() if m == "mean of four")); print("     ", {m: v["mean"] for m, v in q.items()})
for n, q in o["differences"].items(): print(n, f(q["mean of four"]))
print("day against day", {m: f(v) for m, v in o["day against day"].items()})
