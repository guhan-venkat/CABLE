"""One member of CABLE fitted again, with its own code written from SPEC.md for the solution, for many versions of the second input. The EEG part stays as it is.
    python refit.py held|nat|ucl MEMBER [variant groups: base,shift,h,body]       (4 threads at most: OPENBLAS_NUM_THREADS)
Every variant is fitted on the training people and scored in the test people: 7 signals, the 6 regions without the global signal (taken out within the scan), heart rate and its spread as targets."""
import os, sys; os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("RT", "3"); os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"]; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from base import *
import time
name, mem = sys.argv[1], sys.argv[2]; groups = sys.argv[3].split(",") if len(sys.argv) > 3 else ["base", "shift", "h"]; s = setup(name)
import numpy as np, cablea as c, heart as h
from scipy.linalg import cho_factor, cho_solve
t0 = time.time(); runs = c.runs_of(s["set"], c.MEM[mem]["fams"]); F = [c.b9lib.featurize(r, c.MEM[mem]).astype(np.float64) for r in runs]; n = [int(r["valid"].sum()) for r in runs]; mm = [f[r["valid"]].sum(0) for f, r in zip(F, runs)]; A = [c.alertness(r) for r in runs]; VR = [c.vols(r) for r in runs]; Bl = c.lag_basis(); HR = [h.rows(r)[:, :2] for r in runs]; subs = [r["sub"] for r in runs]; N = range(len(runs))
for r in runs: [r.pop(k, None) for k in c.MEM[mem]["fams"] + ["abs", "Yraw"]]
Y7 = [r["Ynb"][c.FIRST:].astype(np.float64) for r in runs]
def gsr(y): g = np.c_[np.ones(len(y)), y[:, 6]]; return y[:, :6] - g @ np.linalg.lstsq(g, y[:, :6], rcond=None)[0]
Y = [np.c_[c.zs(y), c.zs(gsr(y)), c.zs(HR[i][VR[i][1]])] for i, y in enumerate(Y7)]
def moved(x, k): return np.roll(x, 0, 0) if k == 0 else (np.vstack([np.repeat(x[:1], k, 0), x[:-k]]) if k > 0 else np.vstack([x[-k:], np.repeat(x[-1:], -k, 0)]))      # k bins later (k > 0: the model sees an older heart)
def others(seed):
    rng = np.random.default_rng(seed); o = []
    for i in N: j = rng.choice([k for k in N if subs[k] != subs[i] and runs[k]["set"] == runs[i]["set"]]); o.append(np.resize(HR[j], HR[i].shape))
    return o
def crf(x):
    t = np.arange(0, 30, .8) + .4; f = .6 * t ** 2.7 * np.exp(-t / 1.6) - 16 / np.sqrt(2 * np.pi * 9) * np.exp(-.5 * (t - 12) ** 2 / 9); f = f / np.abs(f).sum(); q = x[:, 0]; return np.convolve(np.r_[np.repeat(q[0], len(f) - 1), q], f, "valid")[:, None]
V = {"none": None, "own": HR}                                                                     # name -> list of courses on the .8 s grid (or a pair: courses, options)
if "base" in groups: V.update({"other person, fitted again (1)": others(1), "other person, fitted again (2)": others(2), "other person, fitted again (3)": others(3), "own, reversed in time": [x[::-1].copy() for x in HR], "rate only": [x[:, :1] for x in HR], "spread only": [x[:, 1:] for x in HR]})
if "shift" in groups: V.update({f"heart {k * .8:+.0f} s older" if k > 0 else f"heart {-k * .8:.0f} s newer (uses the future)": [moved(x, k) for x in HR] for k in (75, 56, 38, 30, 19, 10, 5, 3, -3, -5, -10, -19, -38, -75)})
if "body" in groups:
    z = np.load(OUT / "refute_x/nat_extra.npz"); sh = lambda i: runs[i]["run"].split(":")[-1]
    def fdgrid(i): fd = np.nan_to_num(z[f"{sh(i)}|fd"].astype(float)); L = len(HR[i]); v = np.clip(np.floor(((np.arange(L) + 1) * .8) / runs[i]["tr"]).astype(int) - 1, 0, len(fd) - 1); d = np.r_[0, np.diff(np.log(fd + .02))]; return np.c_[np.log(fd + .02)[v], d[v]]      # a volume's movement is known when the volume is over
    def fit(x, L): x = np.asarray(x, float); return x[:L] if len(x) >= L else np.vstack([x, np.repeat(x[-1:], L - len(x), 0)])
    FDg = [fdgrid(i) for i in N]; have = [f"{sh(i)}|breath" in z.files and f"{sh(i)}|eye" in z.files for i in N]; BR = [fit(z[f"{sh(i)}|breath"], len(HR[i])) if f"{sh(i)}|breath" in z.files else np.zeros((len(HR[i]), 2)) for i in N]; EY = [fit(z[f"{sh(i)}|eye"], len(HR[i])) if f"{sh(i)}|eye" in z.files else np.zeros((len(HR[i]), 2)) for i in N]
    V.update({"movement": FDg, "movement + heart": [np.c_[a, b] for a, b in zip(FDg, HR)], "breath": BR, "breath + heart": [np.c_[a, b] for a, b in zip(BR, HR)], "eye": EY, "eye + heart": [np.c_[a, b] for a, b in zip(EY, HR)], "movement + breath + eye": [np.c_[a, b, d] for a, b, d in zip(FDg, BR, EY)], "movement + breath + eye + heart": [np.c_[a, b, d, e] for a, b, d, e in zip(FDg, BR, EY, HR)]})
if "belt" in groups:                                                                             # NATVIEW, runs with a belt: the belt signal itself (value, slope), its size and rate, then the heart on top; runs without a belt get zeros and are left out of the score
    z = np.load(OUT / "refute_x/nat_extra.npz"); zb = np.load(OUT / "nat_belt.npz"); sh = lambda i: runs[i]["run"].split(":")[-1]; fit2 = lambda x, L: np.asarray(x[:L], float) if len(x) >= L else np.vstack([np.asarray(x, float), np.repeat(np.asarray(x[-1:], float), L - len(x), 0)])
    HASB = [f"{sh(i)}|belt" in zb.files and f"{sh(i)}|breath" in z.files for i in N]; WV = [fit2(zb[f"{sh(i)}|belt"], len(HR[i])) if HASB[i] else np.zeros((len(HR[i]), 2)) for i in N]; BB = [fit2(z[f"{sh(i)}|breath"], len(HR[i])) if HASB[i] else np.zeros((len(HR[i]), 2)) for i in N]; print("runs with a belt", sum(HASB))
    V.update({"belt signal": WV, "belt signal + size + rate": [np.c_[a, b] for a, b in zip(WV, BB)], "belt signal + size + rate + heart": [np.c_[a, b, d] for a, b, d in zip(WV, BB, HR)]})
else: HASB = [True] * len(runs)
if "film" in groups:                                                                             # the heart of another person during the same film, rest or checkerboard (time in the scan and the film are the same, the person is not)
    kind = lambda i: runs[i]["run"].split(":")[-1].split("-", 2)[2].rsplit("-", 1)[0] if runs[i]["run"][-2] == "-" else runs[i]["run"].split(":")[-1].split("-", 2)[2]
    def film(seed):
        rng = np.random.default_rng(seed); o = []; miss = 0
        for i in N: k = [j for j in N if subs[j] != subs[i] and kind(j) == kind(i)]; miss += not k; o.append(np.resize(HR[rng.choice(k)], HR[i].shape) if k else np.zeros_like(HR[i]) + 60.)
        print("kinds", len({kind(i) for i in N}), "without a partner", miss); return o
    def filmmean():
        o = []
        for i in N: k = [j for j in N if subs[j] != subs[i] and kind(j) == kind(i)]; L = len(HR[i]); o.append(np.mean([(lambda x: (x - x.mean(0)) / x.std(0))(np.resize(HR[j], HR[i].shape)) for j in k], 0) if k else np.zeros_like(HR[i]))
        return o
    V.update({"another person, same film (1)": film(1), "another person, same film (2)": film(2), "mean heart of all others, same film": filmmean()})
if "crf" in groups: V.update({"rate through the published cardiac response": [crf(x) for x in HR]})
if "h" in groups: V.update({f"own, h = {q}": (HR, dict(h=q)) for q in (3., 10., 30., 300., 1000., 3000.)})
sp = {k: v for k, v in c.splits_of(s["set"], runs, "tv").items() if (Path(s["d1"]) / f"{k}.npz").exists()}; P = {v: {} for v in V}; IN = {}
if name == "dev": sp = {k: v for k, v in sp.items() if subs[v[1][0]] not in c.HELD}
print(name, mem, len(runs), "runs", len(sp), "splits", len(V), "variants", f"loaded {time.time()-t0:.0f}s", flush=True); chk = []
for k, (tr, te) in sp.items():
    z1 = np.load(Path(s["d1"]) / f"{k}.npz"); z0 = np.load(Path(s["d0"]) / f"{k}.npz"); pk = json.loads(str(z1["picked"])); g, lam, h0 = (pk["g"], pk["lam"], pk["h"]) if s["key"] == "ens" else (0., pk["lam"], pk["h"]); pk = json.loads(str(z1["picked_nostate"])) if s["key"] != "ens" else pk; g, lam, h0 = pk["g"], pk["lam"], pk["h"]
    G, st = c.design(F, runs, n, mm, A, VR, tr, te, Bl); use = tr + te; XE = {i: c.inputs(G[i], st[i], g) for i in use}; pers = sorted({subs[i] for i in tr}); cen = {i: XE[i] - XE[i].mean(0) for i in tr}; D0 = XE[tr[0]].shape[1]; EE = {q: sum(cen[i].T @ cen[i] for i in tr if subs[i] == q) for q in pers}; Eb = {q: sum(cen[i].T @ Y[i] for i in tr if subs[i] == q) for q in pers}
    for v, x in V.items():
        x, o = x if isinstance(x, tuple) else (x, {}); q0 = np.sqrt(o.get("h", h0))
        if x is None: H = {i: np.zeros((len(XE[i]), 0)) for i in use}
        else: pop = np.mean([x[i].var(0) for i in tr], 0); H = {i: q0 * c.lagged(h.causal(x[i], pop), np.ones(x[i].shape[1]), VR[i][1], Bl) for i in use}
        m = H[tr[0]].shape[1]; L, C, keep = np.eye(D0 + m), 0., {}
        for q in pers:
            S = np.zeros((D0 + m, D0 + m)); S[:D0, :D0] = EE[q]; b = np.zeros((D0 + m, Y[0].shape[1])); b[:D0] = Eb[q]
            for i in tr:
                if subs[i] == q and m: hc = H[i] - H[i].mean(0); S[:D0, D0:] += cen[i].T @ hc; S[D0:, D0:] += hc.T @ hc; b[D0:] += hc.T @ Y[i]
            S[D0:, :D0] = S[:D0, D0:].T; M = .3 * S; M[np.diag_indices(len(M))] += lam; cf = cho_factor(M, lower=True, check_finite=False); K = cho_solve(cf, S, check_finite=False); u = cho_solve(cf, b, check_finite=False); L += K; C = C + u
            if "h" in groups and v.startswith("own"): keep[q] = (K, u)
        w = np.linalg.solve(L, C)
        for i in te: P[v][i] = np.c_[XE[i], H[i]] @ w
        for q, (K, u) in keep.items():
            wq = np.linalg.solve(L - K, C - u)
            for i in tr:
                if subs[i] == q: IN.setdefault((v, k), {}).setdefault(q, []).append(c.corr(np.c_[XE[i], H[i]] @ wq[:, :7], Y[i][:, :7]).mean())
        if v in ("none", "own"):
            z = z0 if v == "none" else z1; key = [f"{mem}|{runs[i]['run']}" for i in te]
            if s["key"] == "ens": chk.append((v, max(float(np.abs(P[v][i][:, :7] - z[a]).max()) for i, a in zip(te, key))))
    print("  split", k, "g", g, "lam", lam, "h", h0, f"{time.time()-t0:.0f}s", flush=True)
print("largest difference to the saved predictions of this member:", {v: max([x for a, x in chk if a == v] or [float("nan")]) for v in ("none", "own")})
def people(f):
    o = {}
    for i in P["none"]:
        if HASB[i]: o.setdefault(subs[i], []).append(f(i))
    return np.array([np.mean(o[u], 0) for u in sorted(o)])
R = {"people": sorted({subs[i] for i in P["none"] if HASB[i]})}; base = people(lambda i: c.corr(P["none"][i][:, :7], Y7[i]).mean()); bg = people(lambda i: c.corr(P["none"][i][:, 7:13], gsr(Y7[i])).mean()); print(f"{'without heart':44s} 7 signals {show(base)} | regions without global {show(bg)}")
print("EEG predicts the rate:", show(people(lambda i: c.corr(P["none"][i][:, 13:14], Y[i][:, 13:14])[0])), "| its spread:", show(people(lambda i: c.corr(P["none"][i][:, 14:15], Y[i][:, 14:15])[0]))); R["EEG to heart rate"] = tint(people(lambda i: c.corr(P["none"][i][:, 13:14], Y[i][:, 13:14])[0])); R["EEG to spread"] = tint(people(lambda i: c.corr(P["none"][i][:, 14:15], Y[i][:, 14:15])[0])); R["without"] = dict(r=tint(base), people=[float(x) for x in base], gsr=tint(bg))
for v in V:
    if v == "none": continue
    a = people(lambda i: c.corr(P[v][i][:, :7], Y7[i]).mean()) - base; b = people(lambda i: c.corr(P[v][i][:, 7:13], gsr(Y7[i])).mean()) - bg; sg = people(lambda i: c.corr(P[v][i][:, :7], Y7[i])) - people(lambda i: c.corr(P["none"][i][:, :7], Y7[i])); R[v] = dict(gain=tint(a), people=[round(float(x), 5) for x in a], gsr=tint(b), gsr_people=[round(float(x), 5) for x in b], signals=[round(float(x), 4) for x in sg.mean(0)]); print(f"{v:44s} gain {show(a)} | regions fitted and scored without global {show(b)}")
if "h" in groups:
    for v in [q for q in V if q.startswith("own")]: x = [np.mean([np.mean(r) for r in d.values()]) for (a, k), d in IN.items() if a == v]; R[v]["inner"] = float(np.mean(x)); print(f"   inside the training people, {v}: {np.mean(x):.4f}")
f = OUT / f"refit_{name}_{mem}_{'_'.join(groups)}.json"; f.write_text(json.dumps(R)); np.savez(OUT / f"refit_{name}_{mem}_{'_'.join(groups)}.npz", **{f"{v}|{runs[i]['run']}": P[v][i].astype(np.float32) for v in P for i in P[v] if v in ("none", "own", "rate only") or "movement" in v or "breath" in v or "eye" in v}); 
if "belt" in groups:                                                                             # what the heart adds on top of the belt
    a, b = "belt signal + size + rate", "belt signal + size + rate + heart"; v = people(lambda i: c.corr(P[b][i][:, :7], Y7[i]).mean() - c.corr(P[a][i][:, :7], Y7[i]).mean()); print("heart on top of EEG and everything from the belt:", show(v)); print("the belt on top of EEG and heart:", show(people(lambda i: c.corr(P[b][i][:, :7], Y7[i]).mean() - c.corr(P["own"][i][:, :7], Y7[i]).mean())))
print("REFIT_DONE", name, mem, f"{time.time()-t0:.0f}s")
