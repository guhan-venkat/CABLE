"""Exploratory, after the result (nothing here was announced in the protocol).   python explore.py CAL OUT.json
1 which part of the motion-and-pulse control matters: displacement alone, pulse alone, both, and as a control for lost degrees of freedom both taken from another person's run of the same task
2 is the personal part of the prediction the same on both days after the population prediction itself is taken out of it?"""
import json, sys
import numpy as np, score_twoday as S, runs as N
U, P, Y = S.load(sys.argv[1]); base = "/data/nat"; arms = ("pop", "day", "same", "daym", "sham"); P = {a: P[a] for a in arms}; o = {}; F, H = {}, {}
for n in U["runs"]:
    fd = np.load(f"{base}/fmri/{n}.npz")["fd"].astype(float); b = np.load(f"{base}/eeg/{n}.npz")["rpeaks"]; t = np.arange(len(fd)) * 2.1 + 1.05; F[n], H[n] = fd, np.interp(t, (b[1:] + b[:-1]) / 2, 60 / np.diff(b))
lag = lambda x, k: np.r_[np.full(k, x[0]), x[:len(x) - k]]
def table(sig):
    Z = {}
    for n in U["runs"]:
        L = len(Y[n]) + S.FIRST; X = [np.r_[x, np.full(max(0, L - len(x)), x[-1])][:L] for x in sig(n)]; z = np.stack([lag(x, k) for x in X for k in (0, 2, 4, 6, 8)], 1)[S.FIRST:]; z = np.c_[np.ones(len(z)), S.zs(z)]; Z[n] = np.eye(len(z)) - z @ np.linalg.pinv(z)
    return S.Table(U, {a: {n: Z[n] @ v for n, v in q.items()} for a, q in P.items()}, {n: Z[n] @ y for n, y in Y.items()})
rng = np.random.default_rng(0); mate = {n: rng.choice([m for m in U["runs"] if N.person(m) != N.person(n) and N.stim(m) == N.stim(n)] or [m for m in U["runs"] if N.person(m) != N.person(n) and len(Y[m]) >= len(Y[n]) - 5]) for n in U["runs"]}
for name, T in (("nothing", S.Table(U, P, Y)), ("displacement", table(lambda n: (F[n],))), ("pulse", table(lambda n: (H[n],))), ("both", table(lambda n: (F[n], H[n]))), ("both, of another person", table(lambda n: (F[mate[n]], H[mate[n]])))):
    o[name] = {k: {f"{x} - {y}": T.compare(x, y, d) for x, y in (("day", "pop"), ("same", "pop"), ("day", "sham"))} for k, d in (("day 2", 1), ("day 1", 0), ("both directions", None))}; v = o[name]; print(f"taken out: {name:26s}", " | ".join(f"{k}: pop {v[k]['day - pop']['b']:.3f} gain {v[k]['day - pop']['diff'][0]:+.4f} [{v[k]['day - pop']['diff'][1]:+.4f}, {v[k]['day - pop']['diff'][2]:+.4f}] p {v[k]['day - pop']['p']:.5f}" for k in v), flush=True)
T = S.Table(U, P, Y)
def part(a, n):
    d, q = S.zs(P[a][n] - P["pop"][n]), S.zs(P["pop"][n]); return d - q * (d * q).mean(0)
for d, k in ((1, "day 2"), (0, "day 1")):
    w = {}
    for a in ("daym", "sham"):
        v = [np.mean([S.corr(part(a, n), part("same", n)).mean() for n in T.test_runs(q, d) if n in P[a] and n in P["same"]]) for q in sorted(U["days"])]; w[a] = v; o.setdefault("personal part without the population prediction, r with the same day", {}).setdefault(k, {})[a] = dict(r=S.ci(v), p=round(S.flip(v), 5))
    x = np.array(w["daym"]) - np.array(w["sham"]); o["personal part without the population prediction, r with the same day"][k]["daym - sham"] = dict(r=S.ci(x), p=round(S.flip(x), 5))
print(json.dumps(o["personal part without the population prediction, r with the same day"])); json.dump(o, open(sys.argv[2], "w"), indent=1)
