"""Every statistic of the paper that compares models, straight from the result files.   python paper_numbers.py RESULTS [OUT.json]
Person = unit. Printed: mean [95% t interval] people above zero / people, p of the two-sided sign-flip test (100,000 draws, fixed seed).
The same numbers go to OUT.json under short names, so that text, tables and figures can be checked against one file."""
import json, os, sys
import numpy as np
from scipy.stats import t as tdist
R = sys.argv[1].rstrip("/") + "/"; OUT = sys.argv[2] if len(sys.argv) > 2 else R + "numbers.json"; N = {}
J = lambda f: json.load(open(R + f)); C = lambda f: J("controls/" + f + ".json")
short = lambda u: str(u).split(":")[-1].replace("nat", "sub")
rng = np.random.default_rng(20261230)
SIGNS = np.asfortranarray((rng.integers(0, 2, (100000, 136)) * 2 - 1).astype(np.float64))                   # one table of 100,000 draws, shared by all tests
def flip(d): d = np.asarray(d, float); return (1 + int((np.abs(SIGNS[:, :len(d)] @ d) / len(d) >= abs(d.mean()) - 1e-12).sum())) / 100001
def half(d): return tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
def stat(name, d, test=True, show=True):
    d = np.asarray(d, float); h = half(d); s = dict(mean=d.mean(), low=d.mean() - h, high=d.mean() + h, up=int((d > 0).sum()), n=len(d)); s = {k: round(v, 7) if isinstance(v, float) else v for k, v in s.items()}
    if test: s["p"] = round(flip(d), 6)
    N[name] = s
    if show: print(f"  {name:62s} {s['mean']:+.4f} [{s['low']:+.4f}, {s['high']:+.4f}] {s['up']}/{s['n']}" + (f"  p {s['p']:.5f}" if test else ""))
    return d
def head(t): print("\n## " + t)
seven = lambda x: np.array([np.mean(v[:7]) if isinstance(v, list) else v for v in x], float)
def vec(D, key):
    """{person: mean of the seven signals} of one model of a versus.py file"""
    return dict(zip(map(short, D["people"]), seven(D["r"][key])))
def arr(d, U): return np.array([d[u] for u in U])

# ------------------------------------------------------------------ the four data sets, one value per person and model
SETS = dict(neurobolt="C1a", ds003768="C3", natview="nat", ds000116="C4"); NICE = dict(neurobolt="NeuroBOLT data", ds003768="Penn State", natview="NATVIEW", ds000116="oddball", ucl="UCL")
V, U = {}, {}
for s, a in SETS.items():
    D = J(f"new_people_{s}.json"); U[s] = [short(u) for u in D["people"]]; o = {}
    for k, q in dict(cable="cable", mel="mel2", ridge="mel2ridge", siren="siren", sparcnet="sparcnet", unebolt="unebolt", neurobolt="neurobolt").items():
        q = q if q in D["r"] else {"mel2ridge": "melridge"}.get(q, q)
        if q in D["r"]: o[k] = vec(D, q)
    A = C("arms_" + a)
    for k, q in dict(one="own", raw="raw", level="level", popw="popw", fixed="fixed").items(): o[k] = vec(A, q)
    L = C("simple_" + s); o["loud"], o["drowsy"] = vec(L, "loud"), vec(L, "drowsy"); assert max(abs(vec(L, "cable")[u] - o["cable"][u]) for u in U[s]) < 2e-3, s
    M = J(f"average/{s}.json"); o["ensemble"], o["cable+ensemble"] = vec(M, "the others alone"), vec(M, "half the others"); c = J(f"curves/{s}.json"); o["curve"] = vec(c, "kassinopoulos2019"); o["chang"] = vec(c, "chang2009")
    T = C("takeout_" + s)["r"]["as measured"]; o["heart"] = {short(u): float(np.mean(v)) for u, v in T["heart"].items()}; V[s] = {k: arr(v, U[s]) for k, v in o.items()}
NET = ("siren", "mel", "sparcnet", "unebolt")
def pool(f): return np.concatenate([f(V[s], s) for s in SETS])
head("1. Accuracy in held-out participants")
for s in SETS:
    print(f" {NICE[s]}: " + "  ".join(f"{k} {v.mean():.3f}" for k, v in V[s].items()))
    for k, v in V[s].items(): N[f"r/{s}/{k}"] = round(v.mean(), 4)
    h = half(V[s]["cable"]); print(f"   CABLE {V[s]['cable'].mean():.3f} [{V[s]['cable'].mean() - h:.3f}, {V[s]['cable'].mean() + h:.3f}], people {V[s]['cable'].min():.2f} to {V[s]['cable'].max():.2f}")
    for k in V[s]:
        if k not in ("cable",): stat(f"cable-{k}/{s}", V[s]["cable"] - V[s][k], show=k in NET + ("neurobolt", "ridge", "ensemble", "curve", "loud", "heart", "one", "cable+ensemble"))
for s in SETS:
    for k in NET + ("neurobolt", "ridge", "loud", "curve"):
        if k in V[s]: stat(f"one-{k}/{s}", V[s]["one"] - V[s][k], show=k in ("siren", "mel", "loud"))
head("1b. All 93 participants together")
for k in NET + ("ridge", "ensemble", "loud", "curve", "heart", "one", "drowsy"): stat(f"cable-{k}/all", pool(lambda v, s: v["cable"] - v[k]))
for k in NET + ("ridge", "loud", "ensemble"): stat(f"one-{k}/all", pool(lambda v, s: v["one"] - v[k]))
best = {s: max(NET, key=lambda k: V[s][k].mean()) for s in SETS}; print("  best network of each set:", best); stat("cable-best network of the set/all", pool(lambda v, s: v["cable"] - v[best[s]])); stat("one-best network of the set/all", pool(lambda v, s: v["one"] - v[best[s]]))
for k in NET: stat(f"{k}-loud/all", pool(lambda v, s: v[k] - v["loud"])); stat(f"{k}-curve/all", pool(lambda v, s: v[k] - v["curve"]))
stat("cable+ensemble minus cable/all", pool(lambda v, s: v["cable+ensemble"] - v["cable"]))
for k in NET: x, y = pool(lambda v, s: v["cable"] - v["cable"].mean()), pool(lambda v, s: v[k] - v[k].mean()); print(f"  correlation over people, CABLE and {k}, inside the sets: {np.corrcoef(x, y)[0, 1]:.3f}; by set " + " ".join(f"{np.corrcoef(V[s]['cable'], V[s][k])[0, 1]:.3f}" for s in SETS))
D = V["neurobolt"]; held = [i for i, u in enumerate(U["neurobolt"]) if u in ("sub07", "sub11", "sub16", "sub18", "sub21")]; dev = [i for i in range(22) if i not in held]
print("  the five and the seventeen of the NeuroBOLT data:"); [print(f"   {k:10s} five {D[k][held].mean():.3f} seventeen {D[k][dev].mean():.3f} lead of CABLE {(D['cable'] - D[k])[held].mean():+.3f} {(D['cable'] - D[k])[dev].mean():+.3f}") for k in D if k not in ("cable+ensemble",)]

# ------------------------------------------------------------------ alignment
head("2. Alignment (single linear model)")
for a, b in (("one", "raw"), ("one", "level"), ("one", "popw"), ("one", "fixed"), ("raw", "siren"), ("raw", "mel"), ("raw", "sparcnet"), ("raw", "unebolt"), ("raw", "loud")):
    stat(f"{a}-{b}/all", pool(lambda v, s: v[a] - v[b]))
    for s in SETS: stat(f"{a}-{b}/{s}", V[s][a] - V[s][b], show=b in ("raw", "level", "fixed"))
stat("raw-best network of the set/all", pool(lambda v, s: v["raw"] - v[best[s]]))
SITE = {}
for t, f in dict(ucl_dev="arms_ZS1_ucl", odd_dev="arms_ZS1_odd", ucl_two="arms_ZS_ucl", odd_two="arms_ZS_odd").items():
    A = C(f); SITE[t] = {k: seven(A["r"][q]) for k, q in dict(one="own", raw="raw", level="level", popw="popw", fixed="fixed", mel="mel2", siren="siren", sparcnet="sparcnet", unebolt="unebolt", loud="loud").items() if q in A["r"]}; print(f" {t}: " + "  ".join(f"{k} {v.mean():.3f}" for k, v in SITE[t].items()))
    for k, v in SITE[t].items(): N[f"r/{t}/{k}"] = round(v.mean(), 4)
    for b in ("raw", "level", "popw", "fixed", "siren", "mel", "loud"): stat(f"one-{b}/{t}", SITE[t]["one"] - SITE[t][b], show=b in ("raw", "loud"))
    stat(f"raw-siren/{t}", SITE[t]["raw"] - SITE[t]["siren"], show=False)
for a, q in (("dev", ("ucl_dev", "odd_dev")), ("two", ("ucl_two", "odd_two"))):
    for b in ("raw", "level", "popw", "fixed", "siren", "mel", "sparcnet", "loud"): stat(f"one-{b}/both sites, {a}", np.concatenate([SITE[t]["one"] - SITE[t][b] for t in q]))
    for b in ("siren", "mel", "loud"): stat(f"raw-{b}/both sites, {a}", np.concatenate([SITE[t]["raw"] - SITE[t][b] for t in q]))

# ------------------------------------------------------------------ new sites: CABLE itself (version without the alertness term)
head("3. New sites")
E = J("newsites_extra.json"); X = {}
for t, f, c in (("h1", "newsites_h1.json", "ucl"), ("k2a", "newsites_k2a.json", "ds000116"), ("h2", "newsites_h2.json", "ucl"), ("k2b", "newsites_k2b.json", "ds000116")):
    D = J(f); P = [short(u) for u in D["people"]]; r = {k: seven(v) for k, v in D["r"].items()}; assert [short(u) for u in E[t]["people"]] == P; hi = lambda a, b: max((r[a], r[b]), key=np.mean); cu = J(f"curves/{c}.json"); w = dict(zip(map(short, cu["people"]), seven(cu["r"]["kassinopoulos2019"])))
    o = dict(cable=r["CABLE"], mel=hi("MEL network, running scaling", "MEL network, scaled by training people"), ridge=hi("MEL ridge, running scaling", "MEL ridge, scaled by training people"), siren=r["SIREN"], sparcnet=r["SPaRCNet"], one=seven(E[t]["r"]["Single linear model"]), ensemble=seven(E[t]["r"]["Average of the networks"]), curve=arr(w, P))
    if "UnEBOLT" in r: o["unebolt"] = r["UnEBOLT"]
    S = C(dict(h1="simple_h1", k2a="simple_k2a", h2="simple_h2").get(t, "arms_ZS_odd")); lo = dict(zip(map(short, S["people"]), seven(S["r"]["loud"]))); o["loud"] = arr(lo, P); X[t] = o; print(f" {t}: " + "  ".join(f"{k} {v.mean():.3f}" for k, v in o.items()))
    for k, v in o.items(): N[f"r/{t}/{k}"] = round(v.mean(), 4)
    for k in o:
        if k != "cable": stat(f"cable-{k}/{t}", o["cable"] - o[k])
for a, q in (("trained on the NeuroBOLT data", ("h1", "k2a")), ("trained on two sets", ("h2", "k2b"))):
    for k in ("siren", "mel", "sparcnet", "unebolt", "ensemble", "loud", "curve"):
        if all(k in X[t] for t in q): stat(f"cable-{k}/both sites, {a}", np.concatenate([X[t]["cable"] - X[t][k] for t in q]))

# ------------------------------------------------------------------ inputs against models
head("4. Exchange of inputs and models (54 people)")
W = J("swap_people.json"); G = J("equal_sizes/both_people_ng.json") if os.path.exists(R + "equal_sizes/both_people_ng.json") else None; key = sorted(u for q in ("C1a", "C3") for u in W["maps_est"][q]); val = lambda T, m, only=None: np.array([{**T[m]["C1a"], **T[m]["C3"]}[u] for u in key if only is None or u.startswith(only)])
print("  models:", sorted(W)); print("  without the global signal:", sorted(G) if G else None)
for only in (None, "C1a", "C3"):
    tag = {None: "54", "C1a": "neurobolt", "C3": "ds003768"}[only]
    for m in W:
        try: N[f"swap/{tag}/{m}"] = round(val(W, m, only).mean(), 4)
        except KeyError: continue
    print(f"  {tag}: " + "  ".join(f"{m} {N[f'swap/{tag}/{m}']:.4f}" for m in sorted(W) if f"swap/{tag}/{m}" in N))
B = J("equal_sizes/both_people.json"); print("  both_people models:", sorted(B)); print("  " + "  ".join(f"{m} {val(B, m).mean():.4f}" for m in sorted(B) if set(B[m]) >= {"C1a", "C3"}))
if G: print("  six regions, global signal removed: " + "  ".join(f"{m} {val(G, m).mean():.4f}" for m in sorted(G) if set(G[m]) >= {"C1a", "C3"}))
def boot(num, den, n=20000):
    """share of the correlation that is left: ratio of the means over people, 95% bootstrap interval"""
    i = rng.integers(0, len(num), (n, len(num))); q = num[i].mean(1) / den[i].mean(1); return num.mean() / den.mean(), *np.percentile(q, [2.5, 97.5])
for a, b in (("maps_est", "morlet_est"), ("maps_est", "fine_est"), ("maps_mlp", "morlet_mlp"), ("siren_m01", "siren"), ("sparcnet_m01", "sparcnet"), ("siren_ea", "siren"), ("sparcnet_ea", "sparcnet"), ("maps_mlp", "maps_est"), ("siren_m01", "maps_est"), ("sparcnet_m01", "maps_est"), ("morlet_mlp", "morlet_est"), ("maps_est", "siren"), ("maps_est", "sparcnet"), ("maps_est", "morlet_mlp")):
    for only, tag in ((None, "54"), ("C1a", "NeuroBOLT"), ("C3", "Penn State")): stat(f"swap {a}-{b}/{tag}", val(W, a, only) - val(W, b, only))
    stat(f"swap {a}-{b}/54, six regions, global removed", val(G, a) - val(G, b))
head("4b. One ingredient taken out (first member with alertness, 54 people)")
Q = J("ablate_both.json"); k0 = sorted(Q["base"]); b0 = arr(Q["base"], k0); print("  base", round(b0.mean(), 4), "variants", {k: round(arr(v, k0).mean(), 4) for k, v in Q.items() if set(v) >= set(k0)})
for k, v in Q.items():
    if k != "base" and set(v) >= set(k0): stat(f"ablation base-{k}", b0 - arr(v, k0))
head("4c. Size of the network")
Z = J("sizes.json"); names = [k for k in Z["people"] if k.startswith("maps_")]; pe = {k: {u: x[0] for q in ("C1a", "C3") for u, x in Z["people"][k][q].items()} for k in Z["people"]}; k1 = sorted(pe["maps_est"]); w = {k: Z["weights"][k] for k in Z["weights"]}
for f in ("maps", "morlet"):
    ks = sorted((k for k in pe if k.startswith(f + "_") and k in w and not k.endswith("0x0")), key=lambda k: w[k]); lin = arr(pe[f + "_est"], k1); A = np.array([arr(pe[k], k1) for k in ks]); x = np.log10([w[k] for k in ks]); sl = ((x - x.mean()) @ (A - A.mean(0))) / ((x - x.mean()) ** 2).sum(); print(f"  {f}: linear {lin.mean():.4f}; " + "  ".join(f"{k.split('_')[1]} {a.mean():.4f}" for k, a in zip(ks, A)), "| weights", w[ks[0]], "to", w[ks[-1]]); stat(f"size slope per tenfold weights/{f}", sl); stat(f"size mean of the networks-linear/{f}", A.mean(0) - lin); [stat(f"size {k}-linear/{f}", a - lin, show=False) for k, a in zip(ks, A)]
    print("    network minus linear, range:", min(N[f"size {k}-linear/{f}"]["mean"] for k in ks), max(N[f"size {k}-linear/{f}"]["mean"] for k in ks))
print("  sets in sizes.json:", {q: len(v) for q, v in Z["people"]["maps_0x0"].items()})
L = J("lodo_people.json"); print("  left-out sets, methods:", list(L["r"])); LP = [u.split(":")[0] for u in L["people"]]
for m in ("lodo/maps_est", "lodo/maps_mlp", "lodo/maps_mlps", "lodo/fine_est", "lodo/morlet_est", "cv8/maps_est"):
    if m in L["r"]: x = np.array(L["r"][m], float); x = x.mean(1) if x.ndim > 1 else x; print(f"  {m:18s} {x.mean():.4f}  " + " ".join(f"{q} {x[[i for i, v in enumerate(LP) if v == q]].mean():.3f}" for q in sorted(set(LP))))
H3 = J("newsites_h3.json"); hr = {k: seven(v) for k, v in H3["r"].items()}; print("  h3:", {k: round(v.mean(), 4) for k, v in hr.items()}); a0 = hr["linear (CABLE's estimator)"]
for k, v in hr.items():
    if v is not a0: stat(f"left-out sets linear-{k}", a0 - v)

# ------------------------------------------------------------------ what the prediction consists of
head("5. Signals removed")
TK = {s: C("takeout_" + s) for s in (*SETS, "ucl")}; MOD = ("cable", "linear", "siren", "mel", "sparcnet", "unebolt", "heart"); TV = {}
for s, D in TK.items():
    TV[s] = {}
    for tag, T in D["r"].items():
        col = 6 if "g1" in tag or "g7" in tag else 7; us = sorted(T["cable"]); TV[s][tag] = {("mel" if m == "mel2" else m): np.array([np.mean(v[u][:col]) for u in us]) for m, v in T.items()}
        TV[s][tag]["_people"] = us
        if s == "ucl": h1 = C("takeout_ucl_one")["r"][tag]["heart"]; assert sorted(h1) == us; TV[s][tag]["heart"] = np.array([np.mean(h1[u][:col]) for u in us])      # heart-rate model trained on the NeuroBOLT data alone, like the other models of this column
    print(f" {s}: models {[k for k in TV[s]['as measured'] if k != '_people']}; removals {list(D['r'])}; columns {D['regressors']}")
    b = TV[s]["as measured"]
    for tag in ("as measured", "heart", "move", "breath", "eye", "emg", "loops", "body", "other|body", "g1", "g7", "body+g7", "other|body, own g7", "0-0.02 Hz", "0.02-0.05 Hz", "0.05-0.15 Hz"):
        if tag not in TV[s]: continue
        T = TV[s][tag]; print(f"   {tag:20s} n {len(T['_people'])} " + "  ".join(f"{m} {T[m].mean():.3f}" for m in MOD if m in T))
        for m in MOD:
            if m in T: N[f"takeout/{s}/{tag}/{m}"] = round(T[m].mean(), 4)
    for m in ("cable", "siren", "mel", "heart"):
        if m in TV[s]["body"] and TV[s]["body"]["_people"] == b["_people"]: q = boot(TV[s]["body"][m], b[m]); N[f"takeout/{s}/body share left/{m}"] = [round(x, 4) for x in q]; print(f"   share of r left after the body signals, {m}: {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]")
for tag in ("as measured", "body", "g1", "g7", "body+g7", "0-0.02 Hz", "0.02-0.05 Hz", "0.05-0.15 Hz"):
    print(f" CABLE's lead, {tag}")
    for m in MOD[1:]:
        if all(m in TV[s][tag] for s in SETS): stat(f"lead {tag}/{m}/all four", np.concatenate([TV[s][tag]["cable"] - TV[s][tag][m] for s in SETS]))
        if m in TV["ucl"][tag]: stat(f"lead {tag}/{m}/ucl", TV["ucl"][tag]["cable"] - TV["ucl"][tag][m], show=False)
    bn = {s: max((m for m in ("siren", "mel", "sparcnet", "unebolt") if m in TV[s][tag]), key=lambda m: TV[s][tag][m].mean()) for s in TV}
    print("  best network:", {s: (k, round(TV[s][tag][k].mean(), 3)) for s, k in bn.items()}); stat(f"lead {tag}/best network of the set/all four", np.concatenate([TV[s][tag]["cable"] - TV[s][tag][bn[s]] for s in SETS]))
    for s in TV: stat(f"lead {tag}/best network/{s}", TV[s][tag]["cable"] - TV[s][tag][bn[s]]); stat(f"lead {tag}/heart/{s}", TV[s][tag]["cable"] - TV[s][tag]["heart"], show="Hz" in tag)
for m in ("siren", "mel", "sparcnet", "unebolt"): stat(f"growth of the lead, body signals removed/{m}/all four", np.concatenate([(TV[s]["body"]["cable"] - TV[s]["body"][m]) - (TV[s]["as measured"]["cable"] - TV[s]["as measured"][m]) for s in SETS]))
print(" r of CABLE above zero, body and global signal removed:", {s: f"{int((TV[s]['body+g7']['cable'] > 0).sum())}/{len(TV[s]['body+g7']['cable'])}" for s in TV})
head("5b. One delay at a time")
for f in ("C1a", "C3", "nat"):
    for x in ("", "_less_body", "_less_heart"):
        D = C(f"delays_{f}{x}"); t = np.array(D["delay"], float); E1 = np.array(D["eeg"], float); H1 = np.array(D["heart"], float); m = E1.mean(1); i = int(m.argmax()); w9 = t[m >= .9 * m.max()]; z = int(np.abs(t + .6).argmin()); hi = int(H1.mean(1).argmax()); print(f"  {f}{x or ' as measured'}: EEG peak {m.max():.3f} at {t[i]:+.1f} s, within 90% {w9.min():+.1f} to {w9.max():+.1f}, at {t[z]:+.1f} s {m[z]:.3f} ({m[z] / m.max():.0%}); heart peak {H1.mean(1).max():.3f} at {t[hi]:+.1f}"); stat(f"delay peak minus -0.6 s/{f}{x}", E1[i] - E1[z])
head("5c. fMRI cleaned with white-matter and fluid components (Penn State)")
D = C("compcor_stored"); r = {k: seven(v) for k, v in D["r"].items()}; o = V["ds003768"]; names = dict(cable="cable", linear="one", siren="siren", mel2="mel", sparcnet="sparcnet", unebolt="unebolt", mel2ridge="ridge", loud="loud"); perm = [U["ds003768"].index(short(u)) for u in D["people"]]
for k, v in r.items():
    print(f"  {k:10s} {v.mean():.4f}" + (f"  share kept {v.mean() / o[names[k]][perm].mean():.3f}" if k in names else f"  share kept of the published curve {v.mean() / o['curve'][perm].mean():.3f}, of the trained model {v.mean() / o['heart'][perm].mean():.3f}"))
    if k != "cable": stat(f"cleaned fMRI cable-{k}", r["cable"] - v)
    N[f"cleaned fMRI/{k}"] = round(v.mean(), 4)
for k in ("siren", "mel2", "sparcnet", "unebolt", "loud"): stat(f"cleaned fMRI {k}-heart", r[k] - r["heart"])
D = C("compcor_refit"); r = {k: seven(v) for k, v in D["r"].items()}; print("  refitted:", {k: round(v.mean(), 4) for k, v in r.items()})

# ------------------------------------------------------------------ heart rate as an input
head("6. Heart rate as an input")
def two(f): v = next(iter(J(f).values()))["people"]; return np.array([v[u][0] for u in sorted(v)]), np.array([v[u][1] for u in sorted(v)])
GA = {}
for t, f in dict(neurobolt="heart/score_C1a.json", ds003768="heart/score_C3_dev.json", sleep="heart/score_sleep.json", ucl="heart/score_ucl.json", natview_first="heart/score_nat.json", natview="heart/score_nat12.json", ds000116="heart_ds000116.json", held="heart/score_held.json").items(): a, b = two(f); GA[t] = b - a; print(f"  {t}: {a.mean():.4f} -> {b.mean():.4f}"); N[f"heart input/{t}"] = [round(a.mean(), 4), round(b.mean(), 4)]; stat(f"heart gain/{t}", b - a)
stat("heart gain/43 people of the locked test", np.concatenate([GA["ucl"], GA["natview_first"], GA["held"]])); stat("heart gain/60 people", np.concatenate([GA["ucl"], GA["natview_first"], GA["held"], GA["ds000116"]]))
WH = {}
for s in SETS:
    D = J(f"heart/with_heart_{s}.json"); o = {k: (seven(v["alone"]), seven(v["with_heart"])) for k, v in D["models"].items()}; WH[s] = o; print(f"  {s}, prediction combined with the heart model: heart alone {seven(D['heart_alone']).mean():.3f}; " + "  ".join(f"{k} {a.mean():.3f}->{b.mean():.3f}" for k, (a, b) in o.items()))
    for k, (a, b) in o.items():
        stat(f"combined with heart, gain/{k}/{s}", b - a, show=False); N[f"combined with heart/{s}/{k}"] = round(b.mean(), 4)
        if k != "cable": stat(f"combined with heart, cable-{k}/{s}", o["cable"][1] - b)
for k in ("siren", "mel2", "sparcnet", "unebolt"):
    if all(k in WH[s] for s in SETS): stat(f"combined with heart, cable-{k}/all", np.concatenate([WH[s]["cable"][1] - WH[s][k][1] for s in SETS])); stat(f"combined with heart, gain/{k}/all", np.concatenate([WH[s][k][1] - WH[s][k][0] for s in SETS]))
stat("combined with heart, gain/cable/all", np.concatenate([WH[s]["cable"][1] - WH[s]["cable"][0] for s in SETS]))

# ------------------------------------------------------------------ gaps
head("7. Missing volumes: r inside each pass")
PG = {}
for s in ("neurobolt", "ds003768", "natview", "ds000116", "ucl"):
    A, B = C(f"gaps_noeeg_{s}_all"), C(f"gaps_noeeg_{s}_eeg"); print(" " + s)
    for k in A:
        if not all(q in A[k]["r"] for q in ("with", "without", "fMRI alone")): continue
        f, a, h, e = (np.array(x, float) for x in (A[k]["r"]["fMRI alone"], A[k]["r"]["with"], A[k]["r"]["without"], B[k]["r"]["with"])); PG[s, k] = (f, e, h, a); N[f"gap/{s}/{k}"] = [round(x.mean(), 4) for x in (f, e, h, a)]; print(f"  {k:8s} fMRI alone {f.mean():.3f}  +EEG {e.mean():.3f}  +heart {h.mean():.3f}  +both {a.mean():.3f}  coverage {A[k].get('cover')}")
        stat(f"gap both-fMRI alone/{s}/{k}", a - f, show=k in ("gap20", "motion1")); stat(f"gap EEG-heart/{s}/{k}", e - h, show=k == "gap20"); stat(f"gap both-heart/{s}/{k}", a - h, show=k in ("gap20", "motion1")); stat(f"gap EEG-fMRI alone/{s}/{k}", e - f, show=k == "gap20"); stat(f"gap both-EEG/{s}/{k}", a - e, show=k == "gap20"); stat(f"gap heart-fMRI alone/{s}/{k}", h - f, show=False)
for k in ("gap2", "gap20", "motion1"):
    q = [PG[s, k] for s in ("neurobolt", "ds003768", "natview", "ds000116", "ucl")]
    for n, i, j in (("both-heart", 3, 2), ("both-EEG", 3, 1), ("EEG-heart", 1, 2), ("both-fMRI alone", 3, 0), ("EEG-fMRI alone", 1, 0), ("heart-fMRI alone", 2, 0)): stat(f"gap {n}/five sets/{k}", np.concatenate([x[i] - x[j] for x in q]))
mo = {s: [np.mean([PG[s, f"motion{d}"][i] for d in (1, 2, 3)], 0) for i in range(4)] for s in ("neurobolt", "ds003768", "natview", "ds000116", "ucl")}
for s, x in mo.items(): print(f"  movement-shaped gaps, mean of three draws, {s}: " + " / ".join(f"{v.mean():.3f}" for v in x)); N[f"gap/{s}/motion mean of draws"] = [round(v.mean(), 4) for v in x]; stat(f"gap both-fMRI alone/{s}/motion mean of draws", x[3] - x[0]); stat(f"gap both-heart/{s}/motion mean of draws", x[3] - x[2])

# ------------------------------------------------------------------ checks of the comparison
head("8. Were the networks at full strength")
for s, f in dict(neurobolt="mel24_C1a", ds003768="mel24_C3", ds000116="mel24_C4").items():
    D = C(f); r = {k: seven(v) for k, v in D["r"].items()}; print(f"  {s}: " + "  ".join(f"{k} {v.mean():.3f}" for k, v in r.items())); stat(f"cable-MEL with 24 s/{s}", r["cable"] - r["mel24"])
for s in SETS:
    D = C("fixed_" + s); r = {k: np.array(v, float) for k, v in D["r"].items()}; print(f"  {s}, g and lambda fixed on the development people {D['fixed']}: " + "  ".join(f"{k} {v.mean():.4f}" for k, v in r.items())); stat(f"fixed-inner choice/{s}", r["fixed"] - r["inner choice"]); stat(f"fixed-inner choice, g 0/{s}", r["fixed, g 0"] - r["inner choice, g 0"])
for s, f in dict(neurobolt="labram_C1a", ds003768="labram_C3").items():
    D = C(f); r = {k: seven(v) for k, v in D["r"].items()}; print(f"  {s}, pretrained features: " + "  ".join(f"{k} {v.mean():.3f}" for k, v in r.items())); stat(f"own features-pretrained/{s}", r["own"] - r["labram"]); stat(f"UnEBOLT-pretrained features/{s}", r["unebolt"] - r["labram"])
D = C("arms_C1a"); r = {k: seven(v) for k, v in D["r"].items()}; print("  eye and chin channels:", {k: round(v.mean(), 4) for k, v in r.items()}); stat("own-eye and chin channels", r["own"] - r["emg_eog"]); stat("eye and chin channels-UnEBOLT", r["emg_eog"] - r["unebolt"])
D = C("arms_C1a_loops"); r = {k: seven(v) for k, v in D["r"].items()}; print("  12 people with wire loops:", {k: round(v.mean(), 4) for k, v in r.items()}); print("   ", list(r))
for t in ("s4_oo", "s4_no", "s4_on", "s4_nn"): D = C(t); print(f"  oddball, {dict(o='October', n='corrected')[t[3]]} EEG and {dict(o='October', n='corrected')[t[4]]} fMRI: " + "  ".join(f"{k} {seven(v).mean():.4f}" for k, v in D["r"].items())); r = {k: seven(v) for k, v in D["r"].items()}; stat(f"linear-MEL/{t}", r["linear"] - r["mel"])
D = C("byrun_linear"); r = {k: np.array(v, float) for k, v in D["r"]["linear"].items()}; print("  runs apart / people apart, linear:", {k: round(v.mean(), 4) for k, v in r.items()}); stat("runs apart-people apart, linear", r["byrun"] - r["people"])
B6 = J("benchmark.json"); print("  released split of UnEBOLT, 64 regions, mean over six scans:", {k: round(float(np.mean(B6["r"][k])), 4) for k in B6["r"]}, "three runs of its code", {k: round(float(np.mean(v)), 4) for k, v in B6["unebolt_seeds"].items()}, "published", B6["published_unebolt"])
for s in SETS: T = J(f"regions64_{s}.json")["tests"]; print(f"  64 regions, {s}: " + " | ".join(f"{k}: " + ", ".join(f"{m} {v['mean']:.4f} [{v['low']:.3f}, {v['high']:.3f}] {v.get('up')}/{v.get('n')}" for m, v in q.items() if isinstance(v, dict) and "mean" in v) for k, q in T.items()))

# ------------------------------------------------------------------ the rest of the text and of the table of tests
head("9. Alignment, inputs and size once more")
for s in SETS: stat(f"cable-raw/{s}", V[s]["cable"] - V[s]["raw"])
stat("cable-raw/all", pool(lambda v, s: v["cable"] - v["raw"])); stat("cable-one/all, again", pool(lambda v, s: v["cable"] - v["one"]), show=False)
for t, f in dict(h1="arms_ZS1_ucl", k2a="arms_ZS1_odd", h2="arms_ZS_ucl", k2b="arms_ZS_odd").items(): A = C(f); P = [short(u) for u in J(dict(h1="newsites_h1.json", k2a="newsites_k2a.json", h2="newsites_h2.json", k2b="newsites_k2b.json")[t])["people"]]; X[t]["raw"] = arr(vec(A, "raw"), P); N[f"r/{t}/raw"] = round(X[t]["raw"].mean(), 4); stat(f"cable-raw/{t}", X[t]["cable"] - X[t]["raw"])
for a, q in (("trained on the NeuroBOLT data", ("h1", "k2a")), ("trained on two sets", ("h2", "k2b"))):
    for k in ("raw", "one", "ridge"): stat(f"cable-{k}/both sites, {a}", np.concatenate([X[t]["cable"] - X[t][k] for t in q]))
    bn = {t: max((k for k in NET if k in X[t]), key=lambda k: X[t][k].mean()) for t in q}; print("   best network", bn); stat(f"cable-best network/both sites, {a}", np.concatenate([X[t]["cable"] - X[t][bn[t]] for t in q]))
    stat(f"raw-best network/both sites, {a}", np.concatenate([X[t]["raw"] - X[t][bn[t]] for t in q])); stat(f"one-best network/both sites, {a}", np.concatenate([X[t]["one"] - X[t][bn[t]] for t in q]))
trio = (("siren_m01", "siren"), ("sparcnet_m01", "sparcnet"), ("maps_mlp", "morlet_mlp"))
gi = np.mean([val(W, a) - val(W, b) for a, b in trio], 0); gm = np.mean([val(W, "maps_est") - val(W, a) for a, _ in trio], 0); stat("exchange: CABLE's features minus own inputs, mean of three networks", gi); stat("exchange: linear minus network on CABLE's features, mean of three", gm); stat("exchange: input effect minus model effect", gi - gm)
gi = np.mean([val(G, a) - val(G, b) for a, b in trio], 0); gm = np.mean([val(G, "maps_est") - val(G, a) for a, _ in trio], 0); stat("exchange, regions without the global signal: inputs", gi); stat("exchange, regions without the global signal: model", gm)
N.update({"swap/54/" + m + ", regions": round(val(G, m).mean(), 4) for m in G if set(G[m]) >= {"C1a", "C3"}})
Z6 = Z["tests"]["136 people, whole sets left out, all seven signals"]
for k, v in Z6.items():
    if "slope" in k or "mean of" in k: N[f"left-out sets, size: {k}"] = v; print("  136 people,", k, v)
d = [v["minus the linear model"]["mean"] for k, v in Z6.items() if k.startswith("maps_") and v.get("weights") and not k.endswith("0x0")]; N["left-out sets, size: range of the twelve"] = [min(d), max(d)]; print("  136 people, twelve networks minus linear:", min(d), max(d), "linear", Z6["maps_est"]["r"])
lo = {k: np.array(v, float) for k, v in L["r"].items()}; who = np.array(LP)
for a, b in (("lodo/maps_mlp", "lodo/maps_est"), ("lodo/maps_est", "lodo/fine_est"), ("cv8/maps_est", "lodo/maps_est"), ("cv8/maps_mlp", "cv8/maps_est")):
    stat(f"{a}-{b}/119", lo[a] - lo[b])
    for q in ("ucl", "nat"): stat(f"{a}-{b}/{q}", (lo[a] - lo[b])[who == q], show=q == "ucl")
PC = J("people_curve.json"); print("  people curve:", {k: round(float(np.mean(v)), 4) for k, v in PC["r"].items() if k.split("/")[1] in ("est", "mlp")}, PC["sizes"]); N["people curve"] = {k: round(float(np.mean(v)), 4) for k, v in PC["r"].items() if k.split("/")[1] in ("est", "mlp")}
SP = J("sites_people.json"); N["sites curve"] = {k: round(float(np.mean(v)), 4) for k, v in SP["r"].items()}; print("  sites:", N["sites curve"], SP["tests"]["5-1"]); N["five sites-one"] = SP["tests"]["5-1"]

head("9b. The primary tests that are not above, and a person's own fMRI")
PR = [("cable-mel/ds003768", N["cable-mel/ds003768"]["p"])]
for f, n in (("rest", "alertness term, rest"), ("sleep", "alertness term, sleep"), ("neurobolt", "alertness term, NeuroBOLT data")):
    r = {k: seven(v) for k, v in J(f"alertness/{f}.json")["r"].items()}; print(f"  {n}: " + " ".join(f"{k} {v.mean():.4f}" for k, v in r.items())); stat(n, r["moving"] - r["fixed"]); stat(n + ", average index so far", r["level"] - r["fixed"], show=False); stat(n + ", index of other scans", r["sham"] - r["fixed"], show=False); N[f"r/{n}"] = [round(r[k].mean(), 4) for k in ("fixed", "moving")]
def own(f, k, arm, base="population"): D = J(f"final/{f}.json")[k]["r"]; return np.array(D[arm], float) - np.array(D[base], float)
for n, f, k, arm in (("one other resting run, first version", "known0_ds003768", "other1", "full"), ("one other resting run, final version, no heart rate", "known0_ds003768", "other1", "fin"), ("one other resting run, final version", "known_ds003768", "other1", "fin"), ("NATVIEW, one other run", "known_natview", "other1", "fin"), ("NATVIEW, three other runs", "known_natview", "other3", "fin"), ("UCL, first 8 min", "known_ucl", "first8", "fin"), ("UCL, first minute", "known_ucl", "first1", "fin")): stat("own fMRI: " + n, own(f, k, arm)); N["r/own fMRI: " + n] = [round(float(np.mean(J(f"final/{f}.json")[k]["r"][q])), 4) for q in ("population", arm)]
g = next(x for x in J("gap_ds003768.json") if (x["task"], x["amount"], x["arm"]) == ("gap", 20, "full")); N["gaps 42 s, first version"] = {k: g[k] for k in ("r", "ref", "diff", "lo", "hi", "p", "better", "people")}; print("  gaps 42 s, first version:", N["gaps 42 s, first version"])
pv = {"P0": N["cable-mel/ds003768"]["p"], "P1": N["alertness term, rest"]["p"], "P2": N["alertness term, sleep"]["p"], "P3": N["own fMRI: one other resting run, first version"]["p"], "P4": g["p"]}; o = sorted(pv, key=pv.get); h, run = {}, 0
for i, k in enumerate(o): run = max(run, min(1, pv[k] * (5 - i))); h[k] = round(run, 6)
N["Holm, five primary tests"] = h; print("  Holm:", h)
UO = {s: J(f"une_own/{s}.json") for s in ("neurobolt", "ds003768")}; print("  UnEBOLT trained further:", {s: {k: (v["way"], len(v["people"]), {a: round(float(np.mean(b)), 4) for a, b in v["r"].items()}) for k, v in D.items()} for s, D in UO.items()})
D = J("c3all_sleep.json")["r"]; E3 = J("c3all_rest.json")["r"]; stat("sleep runs: training on all runs minus resting runs", seven(D["all"]) - seven(D["rest"])); stat("resting runs: training on all runs minus resting runs", seven(E3["all"]) - seven(E3["rest"])); N["r/training on all runs"] = [round(seven(D["rest"]).mean(), 4), round(seven(D["all"]).mean(), 4), round(seven(E3["rest"]).mean(), 4), round(seven(E3["all"]).mean(), 4)]; print("   ", N["r/training on all runs"])

head("9c. State, body signals as inputs, later EEG, start of a scan, frequency of the EEG")
Q = J("questions/stages_ds003768.json")
for k in ("W", "1", "2"): v = Q["rest"][k]; print(f"  resting runs, stage {k}: {len(v['people'])} people " + " ".join(f"{m} {np.mean(x):.4f}" for m, x in v["r"].items())); N[f"stage {k}"] = {"n": len(v["people"]), **{m: round(float(np.mean(x)), 4) for m, x in v["r"].items()}}; stat(f"stage {k}, cable-siren", np.array(v["r"]["CABLE"]) - np.array(v["r"]["siren"]))
N["asleep minus awake"] = Q["rest"]["asleep minus W"]; print("  asleep minus awake:", Q["rest"]["asleep minus W"], "share asleep", str(Q["rest"]["share asleep"])[:200])
D = J("inputs/natview_eye.json"); r = {k: np.array(v, float) for k, v in D["r"].items()}
for a, b in (("eeg+heart", "eeg"), ("eeg+heart+breath", "eeg+heart"), ("eeg+heart+breath+eye", "eeg+heart+breath"), ("eeg+heart+breath+eye", "heart+breath+eye"), ("heart+breath+eye", "eeg")):
    if a in r and b in r: stat(f"NATVIEW inputs {a} - {b}", r[a].mean(1) - r[b].mean(1))
N["r/NATVIEW inputs"] = {k: round(float(v.mean()), 4) for k, v in r.items()}; print("  ", N["r/NATVIEW inputs"])
Bn = J("questions/body_natview.json")["nat_eye"]; q = {k: {a: np.array(b, float) for a, b in v.items()} for k, v in Bn["r"].items()}; print("   without the global signal:", {k: round(float(v["regions"].mean()), 4) for k, v in q.items()}); N["r/NATVIEW inputs, regions without the global signal"] = {k: round(float(v["regions"].mean()), 4) for k, v in q.items()}
D = J("inputs/natview_breath.json"); r = {k: np.array(v, float).mean(1) for k, v in D["r"].items()}; stat("NATVIEW, 149 runs: breathing on top of EEG and heart rate", r["eeg+heart+breath"] - r["eeg+heart"])
LT = {}
for s, f in dict(neurobolt="neurobolt", ds003768="ds003768", ucl="ucl", natview="natview_twelve", ds000116="ds000116").items():
    v = J(f"later/{f}.json")["people"]; r = {k: np.array([x[k] for x in v.values()], float) for k in ("past", "past_h", "later", "later_h")}; LT[s] = r; N[f"later/{s}"] = {k: round(float(x.mean()), 4) for k, x in r.items()}; print(f"  later EEG, {s}: {N[f'later/{s}']}"); stat(f"later EEG and beats/{s}", r["later_h"] - r["past_h"])
one = J("later/natview.json")["people"]; o1 = {k: np.array([x[k] for x in one.values()], float) for k in ("past", "past_h", "later", "later_h")}; q55 = lambda a, b: np.concatenate([LT[s][a] - LT[s][b] if s != "natview" else o1[a] - o1[b] for s in ("ucl", "natview", "ds000116")]); stat("later EEG and beats/55 people of the locked test", q55("later_h", "past_h")); stat("later EEG alone/55 people", q55("later", "past"))
for s in ("ds003768", "natview"):
    P = J(f"start/{s}.json")["people"]; g = lambda k, i: np.array([p[k]["minutes"][i] if p[k]["minutes"][i] is not None else np.nan for p in P.values()], float)
    for i, w_ in enumerate(("0-1.5", "1.5-3", "3-5", "5-10")): d = g("base", i) - g("siren", i); stat(f"start of a scan, {w_} min, cable-siren/{s}", d[~np.isnan(d)])
    N[f"start of a scan/{s}"] = {k: [round(float(np.nanmean(g(k, i))), 4) for i in range(4)] for k in ("base", "siren")}; print("   ", N[f"start of a scan/{s}"])
F = J("questions/fast.json")["people"]; k = sorted(F["base"]); a, b, c = [np.array([F[q][u][0] for u in k]) for q in ("base", "above9", "above13")]; N["EEG above 13 Hz"] = dict(all=round(a.mean(), 4), above9=round(b.mean(), 4), above13=round(c.mean(), 4), share=[round(x, 4) for x in boot(c, a)]); print("  EEG above 13 Hz:", N["EEG above 13 Hz"], len(k), "people")
HL = J("questions/heart_left.json"); N["heartbeat left in the EEG"] = {k: dict(zip(v["bands"], v["median"])) for k, v in HL.items() if isinstance(v, dict) and "median" in v}; print("  heartbeat left:", N["heartbeat left in the EEG"])
MX = J("motionx/ds003768.json"); f = lambda k, a: np.array(MX[k]["r"][a], float); print("  EEG discarded at the hidden volumes, arms:", list(MX["motionx1"]["r"])); N["EEG discarded"] = {k: {a: round(float(np.mean(v)), 4) for a, v in MX[k]["r"].items()} for k in ("motion1", "motionx1", "motionx2", "motionx3")}; print("  ", N["EEG discarded"])
for s in ("neurobolt", "ds003768", "natview", "ds000116"):
    D = J(f"anygap/{s}.json"); r = {k: np.array(v["20"], float) for k, v in D["r"].items()}; N[f"gaps, every model/{s}"] = {k: round(v.mean(), 4) for k, v in r.items()}; bn = max((k for k in ("siren", "sparcnet", "mel2", "unebolt") if k in r), key=lambda k: r[k].mean()); stat(f"gaps, cable-best network ({bn})/{s}", r["cable"] - r[bn]); N[f"gaps, cable-best network/{s}"] = dict(N.pop(f"gaps, cable-best network ({bn})/{s}"), network=bn)
CN = {s: J(f"connect/{s}.json") for s in ("neurobolt", "natview", "ds000116")}; print("  connectivity:", {s: {k: str(v)[:150] for k, v in D["20"].items() if k != "people"} for s, D in CN.items()})
AT = J("heart/alone_tv.json"); N["heart rate alone, validation people added"] = {k: round(float(np.mean([np.mean(x[:7]) for x in v["people"].values()])), 4) for k, v in AT.items()}; print("  heart rate alone:", N["heart rate alone, validation people added"])
for t, f in dict(ucl="heart/score_ucl.json", natview="heart/score_nat12.json", ds000116="heart_ds000116.json", neurobolt="heart/score_C1a.json", ds003768="heart/score_C3_dev.json").items():
    v = next(iter(J(f).values()))["people"]; cu = J(f"curves/{t}.json"); w_ = dict(zip(map(short, cu["people"]), seven(cu["r"]["kassinopoulos2019"]))); al = {short(u): float(np.mean(x[:7])) for u, x in AT[t]["people"].items()}; stat(f"EEG and heart rate minus the heart-rate curve/{t}", np.array([v[u][1] - w_[short(u)] for u in v])); stat(f"EEG and heart rate minus the trained heart-rate model/{t}", np.array([v[u][1] - al[short(u)] for u in v]))
v = next(iter(J("newsites_k2c_nostate.json").values()))["people"]; cu = J("curves/ds000116.json"); w_ = dict(zip(map(short, cu["people"]), seven(cu["r"]["kassinopoulos2019"]))); N["heart input/oddball as a new site"] = [round(float(np.mean([x[i] for x in v.values()])), 4) for i in (0, 1)]; print("  oddball as a new site:", N["heart input/oddball as a new site"]); stat("heart gain/oddball as a new site", np.array([x[1] - x[0] for x in v.values()])); stat("EEG and heart rate minus the heart-rate curve/oddball as a new site", np.array([x[1] - w_[short(u)] for u, x in v.items()]))
SC = {s: J(f"scrambled_{s}.json") for s in SETS}; N["scrambled: fMRI of other people"] = {s: {k: round(float(seven(v).mean()), 4) for k, v in D["r"].items()} for s, D in SC.items()}; print("  predictions against the fMRI of other people:", N["scrambled: fMRI of other people"])

NS = {k: {short(u): float(np.mean(x[:7])) for u, x in v["people"].items()} for k, v in J("heart/new_sites_one_set.json").items()}
for t in ("ucl", "ds000116"): a, b = [arr(NS[f"{t} {w}"], sorted(NS[f"{t} with"])) for w in ("without", "with")]; N[f"heart input/{t}, trained on the NeuroBOLT data"] = [round(a.mean(), 4), round(b.mean(), 4)]; print(f"  {t}, trained on the NeuroBOLT data: {a.mean():.4f} -> {b.mean():.4f}"); stat(f"heart gain/{t}, trained on the NeuroBOLT data", b - a)

head("10. Further rows of the table of tests")
G1 = J("swap_people_unit.json"); stat("test/equal sizes, CABLE's features minus EEG, SIREN and SPaRCNet", np.mean([val(G1, "siren_m01") - val(G1, "siren"), val(G1, "sparcnet_m01") - val(G1, "sparcnet")], 0)); stat("test/equal sizes, linear minus three networks", val(G1, "maps_est") - np.mean([val(G1, a) for a in ("maps_mlp", "siren_m01", "sparcnet_m01")], 0)); print("  equal sizes:", {k: round(val(G1, k).mean(), 4) for k in ("siren_m01", "sparcnet_m01", "maps_est", "maps_mlp")}); N["r/equal sizes"] = {k: round(val(G1, k).mean(), 4) for k in ("siren_m01", "sparcnet_m01")}
stat("test/left-out sets, linear minus one hidden layer", lo["lodo/maps_est"] - lo["lodo/maps_mlp"]); stat("test/left-out sets minus mixed sets, linear minus one hidden layer", (lo["lodo/maps_est"] - lo["lodo/maps_mlp"]) - (lo["cv8/maps_est"] - lo["cv8/maps_mlp"]))
v = next(iter(J("newsites_k2c_nostate.json").values()))["people"]; stat("test/EEG alone minus the heart-rate curve, oddball as a new site", np.array([x[0] - w_[short(u)] for u, x in v.items()]))
f = lambda k, a: np.array(MX[k]["r"][a], float)
for i in (1, 2, 3): stat(f"test/EEG discarded, first version, pattern {i}", f(f"motionx{i}", "without, first version") - f(f"motion{i}", "fMRI alone")); stat(f"test/EEG discarded, with heart rate, pattern {i}", f(f"motionx{i}", "with") - f(f"motion{i}", "fMRI alone")); stat(f"test/EEG discarded, no heart rate, pattern {i}", f(f"motionx{i}", "without") - f(f"motion{i}", "fMRI alone"))
g = J("final/gap_ds000116.json")["gap20"]["r"]; stat("test/gaps, personal minus population weights/ds000116", np.array(g["with"], float) - np.array(g["with, population weights"], float))
g = J("final/gap_natview.json")["gap20"]["r"]; stat("test/gaps, personal minus population weights/natview", np.array(g["with"], float) - np.array(g["with, population weights"], float))
for t, k in (("neurobolt", "first11"), ("ds003768", "other1")):
    r = {a: seven(b) for a, b in UO[t][k]["r"].items()}; stat(f"test/UnEBOLT trained further minus not/{t}", r["unebolt_own"] - r["unebolt"]); stat(f"test/CABLE minus UnEBOLT, both with own fMRI/{t}", r["cable_own"] - r["unebolt_own"])
TD = json.load(open(os.path.join(R, "../twoday/results/twoday.json"))) if os.path.exists(os.path.join(R, "../twoday/results/twoday.json")) else None
if TD: e = TD["day 2 predicted from day 1"]["day - pop"]["each"]; stat("test/another day known, NATVIEW", np.array([a - b for a, b in e.values()]))

head("11. Added on 30 December: averages of members, slow EEG, time asleep")
MB = {s: J(f"controls/members_{f}.json") for s, f in dict(neurobolt="C1a", ds003768="C3", natview="nat", ds000116="C4").items()}; ME = {s: {k: seven(v) for k, v in D["r"].items()} for s, D in MB.items()}
for s in SETS: assert len(ME[s]["all twelve"]) == len(V[s]["cable"]) and np.abs(ME[s]["all twelve"] - V[s]["cable"]).max() < 1e-4, s; N[f"r/averages of members/{s}"] = {k: round(float(v.mean()), 4) for k, v in ME[s].items()}
print("  averages of members:", {s: N[f"r/averages of members/{s}"] for s in SETS}); cat = lambda f: np.concatenate([f(s) for s in SETS]); four, eight, tw, m1 = ((lambda s, k=k: ME[s][k]) for k in ("four not aligned", "eight aligned", "all twelve", "m01"))
for name, f in {"four not aligned minus ensemble": lambda s: four(s) - V[s]["ensemble"], "four not aligned minus best network": lambda s: four(s) - V[s][best[s]], "eight aligned minus ensemble": lambda s: eight(s) - V[s]["ensemble"], "eight aligned minus best network": lambda s: eight(s) - V[s][best[s]], "eight aligned minus four not aligned": lambda s: eight(s) - four(s), "twelve minus eight aligned": lambda s: tw(s) - eight(s)}.items(): stat(f"members, {name}/all", cat(f))
SL = J("questions/slow.json")["tests"]["both"]; N["EEG below 13 Hz"] = SL; print("  EEG below 13 Hz:", SL); N["asleep in the resting runs"] = J("questions/asleep.json"); print("  asleep:", N["asleep in the resting runs"])
N["mean r over 20 of the 57 resting scans"] = J("questions/subset20.json"); print("  20 of 57 scans:", {k: v for k, v in N["mean r over 20 of the 57 resting scans"].items() if k in ("siren", "sparcnet")})

head("12. The networks once more: runs in place of people kept apart, and SIREN on voltages aligned band by band (S11)")
if os.path.exists(R + "controls/byrun_nets.json"):
    D = C("byrun_nets")["r"]
    for n in ("siren", "sparcnet"): r = {k: np.array(v, float) for k, v in D[n].items()}; N[f"runs apart, people apart/{n}"] = [round(r["byrun"].mean(), 4), round(r["people"].mean(), 4)]; print(f"  {n}: runs apart / people apart", N[f"runs apart, people apart/{n}"]); stat(f"runs apart-people apart, {n}", r["byrun"] - r["people"])
if os.path.exists(R + "controls/siren_aligned_voltage_C3.json"):
    E = {s: C(f"siren_aligned_voltage_{s}")["r"] for s in ("C1a", "C3")}; e = lambda m, sets=("C1a", "C3"): np.concatenate([seven(E[s][m]) for s in sets]); assert np.abs(np.sort(e("siren")) - np.sort(val(W, "siren"))).max() < 2e-3 and np.abs(np.sort(e("linear")) - np.sort(val(W, "maps_est"))).max() < 2e-3
    for q, sets in {"54": ("C1a", "C3"), "neurobolt": ("C1a",), "ds003768": ("C3",)}.items(): N[f"SIREN on aligned voltage/{q}"] = {m: round(e(m, sets).mean(), 4) for m in E["C1a"]}; print("  ", q, N[f"SIREN on aligned voltage/{q}"]); stat(f"SIREN aligned band by band-SIREN/{q}", e("ebs", sets) - e("siren", sets)); stat(f"SIREN aligned band by band-linear/{q}", e("ebs", sets) - e("linear", sets))
    m = np.array([e(f"s{k}") for k in (42, 2026, 114514)]); N["SIREN, three single trainings, 54 people"] = dict(means=m.mean(1).round(4).tolist(), sd_of_mean=round(m.mean(1).std(ddof=1), 4), average_of_three_minus_single=round(e("ebs").mean() - m.mean(), 4)); print("  three trainings:", N["SIREN, three single trainings, 54 people"])

head("13. Body signals and the global signal regressed out, with a check that nothing of heart rate is left (V1, V5)")
FB = dict(neurobolt="nb", ds003768="c3", natview="nat", ds000116="c4", ucl_new="h1", ds000116_new="k2a"); BD = {}; REN = dict(mel2="mel", ens="ensemble")
for s, f in FB.items():
    D = J(f"body2/{f}.json"); BD[s] = {}; us = sorted(D["r"]["body"]["cable"]); N[f"body2/{s}/regressors"] = {k: D["regressors"][k] for k in ("heart", "body", "body+g7")}
    for tag, T in D["r"].items():
        if len(T["cable"]) != len(us): continue                                                             # wire loops and breathing were not recorded in everyone
        col = 6 if "g1" in tag or "g7" in tag else 7; BD[s][tag] = {REN.get(m, m): np.array([np.mean(v[u][:col]) for u in us]) for m, v in T.items()}
        for m, v in BD[s][tag].items(): N[f"body2/{s}/{tag}/{m}"] = round(v.mean(), 4)
    N[f"body2/{s}/people"] = len(us); N[f"body2/{s}/by signal"] = {tag: [round(float(np.mean([v[j] for v in D["r"][tag]["cable"].values()])), 4) for j in range(7)] for tag in ("as measured", "body", "g7", "body+g7")}
    q = boot(BD[s]["body"]["cable"], BD[s]["other|body"]["cable"]); N[f"body2/{s}/share left"] = [round(x, 4) for x in q]
    print(f" {s}: {len(us)} people; CABLE as measured {BD[s]['as measured']['cable'].mean():.3f}, another person's regressors {BD[s]['other|body']['cable'].mean():.3f}, body out {BD[s]['body']['cable'].mean():.3f}, body and global signal out {BD[s]['body+g7']['cable'].mean():.3f}; share left {q[0]:.2f} [{q[1]:.2f}, {q[2]:.2f}]; trained heart model after the splines {BD[s]['heart, splines']['heart'].mean():+.3f}, curve {BD[s]['heart, splines']['curve'].mean():+.3f}, body model after the splines {BD[s]['body, splines'].get('all', np.zeros(1)).mean():+.3f}")
B2 = {s: max(NET, key=lambda m: BD[s]["as measured"][m].mean()) for s in FB}; print("  best network:", B2); FOUR, NEWS = tuple(SETS), ("ucl_new", "ds000116_new")
def lead(tag, m=None, a="cable", sets=FOUR): return np.concatenate([BD[s][tag][a] - BD[s][tag][m or B2[s]] for s in sets])
for tag in ("as measured", "other|heart", "heart", "other|body", "body", "semi|body", "g7", "body+g7", "semi|body+g7", "smooth"):
    for a, m, n in (("cable", None, "CABLE-best network"), ("one", None, "single linear-best network"), ("cable", "ensemble", "CABLE-ensemble"), ("cable", "siren", "CABLE-siren"), ("cable", "mel", "CABLE-mel"), ("cable", "heart", "CABLE-heart rate, trained")):
        stat(f"body2 {n}/{tag}/four sets", lead(tag, m, a), show=n in ("CABLE-best network",)); stat(f"body2 {n}/{tag}/new sites", lead(tag, m, a, NEWS), show=False)
        if m is None:
            for s in FB: stat(f"body2 {n}/{tag}/{s}", lead(tag, m, a, (s,)), show=a == "cable" and tag in ("body", "body+g7"))
for q in (FOUR,) + tuple((s,) for s in FB): stat("body2 growth of the lead beyond another person's regressors/" + ("four sets" if len(q) > 1 else q[0]), lead("body", sets=q) - lead("other|body", sets=q))
for q in (FOUR,) + tuple((s,) for s in FOUR): stat("body2 CABLE minus a linear model on body signals alone/" + ("four sets" if len(q) > 1 else q[0]), np.concatenate([BD[s]["as measured"]["cable"] - BD[s]["as measured"]["all"] for s in q]))
print("  a linear model on the body signals alone:", {s: round(BD[s]["as measured"]["all"].mean(), 3) for s in FOUR}); print("  above zero, body and global signal out:", {s: f"{int((BD[s]['body+g7']['cable'] > 0).sum())}/{len(BD[s]['body+g7']['cable'])}" for s in FB})

head("14. The exchange of inputs in all four data sets (U, D2, N)")
def exch(tag):
    B0, A0, O0 = J(f"equal_sizes/both_people{tag}.json"), J(f"equal_sizes/NAT{tag}.json"), J(f"equal_sizes/C4{tag}.json"); o = {}
    for m in A0: o[m] = {s: np.array([d[u] for u in sorted(d)]) for s, d in dict(neurobolt=B0[m]["C1a"], ds003768=B0[m]["C3"], natview=A0[m]["C3"], ds000116=O0[m]["C4"]).items()}
    return o
GROUP = {"93": FOUR, "71": FOUR[1:], "54": FOUR[:2], "39": FOUR[2:], **{s: (s,) for s in FOUR}}; mean3 = lambda f, ks: np.mean([f(k) for k in ks], 0); OWN, MAP = ("siren", "sparcnet", "morlet_mlp"), ("siren_m01", "sparcnet_m01", "maps_mlp")
def two(f): a, b, c, d = (f(m) for m in ("maps_est", "maps_mlp", "morlet_est", "morlet_mlp")); return (a + b - c - d) / 2, (a + c - b - d) / 2, a - b - c + d
def exch_stats(E_, name):
    for g, q in GROUP.items():
        f = lambda m: np.concatenate([E_[m][s] for s in q]); N[f"exchange{name}/r/{g}"] = {m: round(f(m).mean(), 4) for m in E_}; x, y = mean3(f, MAP) - mean3(f, OWN), f("maps_est") - mean3(f, MAP); w_ = g in ("93", "71")
        stat(f"exchange{name}/three networks, features/{g}", x, show=w_); stat(f"exchange{name}/three networks, linear minus network/{g}", y, show=w_); stat(f"exchange{name}/three networks, features minus model/{g}", x - y, show=w_)
        for a, b in zip(MAP, OWN): stat(f"exchange{name}/{b}, features/{g}", f(a) - f(b), show=g == "93"); stat(f"exchange{name}/{b}, linear minus it/{g}", f("maps_est") - f(a), show=g == "93")
        F_, M_, I_ = two(f); stat(f"exchange{name}/2x2 features/{g}", F_, show=w_); stat(f"exchange{name}/2x2 model/{g}", M_, show=w_); stat(f"exchange{name}/2x2 interaction/{g}", I_, show=g == "93")
E7, E6 = exch(""), exch("_ng"); exch_stats(E7, ""); exch_stats(E6, ", regions")
head("average of SIREN, SPaRCNet and the MEL network when all three receive the aligned features (two sets; the predictions of the other two were not kept)")
EF, EV = {s: J(f"features_ensemble/{s}.json") for s in FOUR[:2]}, {}
for s in EF:
    ks = sorted(EF[s]["maps_mlp"]); col = lambda d: np.array([d[k] for k in ks]); by = lambda m: dict(zip(U[s], V[s][m]))
    for m in MAP: assert np.abs(col(EF[s][m]) - E7[m][s]).max() < 1e-3, (s, m)
    EV[s] = dict(ens=col(EF[s]["ensemble on the features"]), linear=E7["maps_est"][s], cable=np.array([by("cable")[short(k)] for k in ks]), own=np.array([by("ensemble")[short(k)] for k in ks]))
for g, q in {"54": tuple(EF), **{s: (s,) for s in EF}}.items():
    f = lambda m: np.concatenate([EV[s][m] for s in q]); N[f"features ensemble/r/{g}"] = {m: round(f(m).mean(), 4) for m in ("ens", "linear", "cable", "own")}; print("  ", g, N[f"features ensemble/r/{g}"])
    for m in ("linear", "cable", "own"): stat(f"features ensemble/minus {m}/{g}", f("ens") - f(m))
for tag in ("body", "g7", "body+g7"):
    for g, q in {"four sets": FOUR, **{s: (s,) for s in FOUR}}.items(): F_, M_, _ = two(lambda m: np.concatenate([BD[s][tag][m] for s in q])); stat(f"exchange, {tag} out/2x2 features/{g}", F_, show=g == "four sets"); stat(f"exchange, {tag} out/2x2 model/{g}", M_, show=g == "four sets")

head("15. Alignment as a grid (V2)")
GF = dict(neurobolt="C1a", ds003768="C3", natview="NAT", ds000116="C4", ucl_dev="ZS1_ucl", odd_dev="ZS1_odd", ucl_two="ZS_ucl", odd_two="ZS_odd"); GR = {}
for s, f in GF.items(): D = J(f"v2/{f}.json"); GR[s] = {k: seven(v) for k, v in D["r"].items() if k != "levelagain"}
for s in SETS: assert np.abs(GR[s]["own"] - V[s]["one"]).max() < 1e-3, s
CELL = {("none", "training"): "rawhp", ("none", "own"): "level", ("common", "training"): "popwfix", ("common", "own"): "popw", ("own", "training"): "fixed", ("own", "own"): "own"}
for n, q, bn in (("four sets", FOUR, {s: V[s][best[s]] for s in SETS}), ("new sites, one training set", ("ucl_dev", "odd_dev"), dict(ucl_dev=X["h1"], odd_dev=X["k2a"])), ("new sites, two training sets", ("ucl_two", "odd_two"), dict(ucl_two=X["h2"], odd_two=X["k2b"]))):
    ref = np.concatenate([bn[s] if isinstance(bn[s], np.ndarray) else bn[s][max((k for k in NET if k in bn[s]), key=lambda k: bn[s][k].mean())] for s in q]); A = {k: np.concatenate([GR[s][k] for s in q]) for k in ("raw", *CELL.values())}; N[f"grid/r/{n}"] = {k: round(v.mean(), 4) for k, v in A.items()}
    w_ = {k: (A[CELL[k, "training"]] + A[CELL[k, "own"]]) / 2 for k in ("none", "common", "own")}
    for a, b in (("common", "none"), ("own", "common"), ("own", "none")): stat(f"grid/whitening {a}-{b}/{n}", w_[a] - w_[b])
    stat(f"grid/scaling own-training people/{n}", np.mean([A[CELL[k, "own"]] - A[CELL[k, "training"]] for k in w_], 0))
    for k, v in A.items(): stat(f"grid/{k}-best network/{n}", v - ref)

head("16. Heart rate through the published curve against every EEG model, by data set (V9)")
for t, o in {**V, **{k: X[k] for k in ("h1", "k2a", "h2", "k2b")}}.items():
    for m in ("cable", "siren", "mel", "sparcnet", "unebolt", "ensemble", "ridge", "loud"):
        if m in o: stat(f"curve/{m}-curve/{t}", o[m] - o["curve"], show=m in ("cable", "siren", "ensemble"))
for a, q in (("one training set", ("h1", "k2a")), ("two training sets", ("h2", "k2b"))):
    for m in ("cable", "siren", "mel", "sparcnet", "unebolt", "ensemble", "ridge"):
        if all(m in X[t] for t in q): stat(f"curve/{m}-curve/both sites, {a}", np.concatenate([X[t][m] - X[t]["curve"] for t in q]))
for m in NET + ("ensemble", "cable"): stat(f"curve/{m}-curve/71", np.concatenate([V[s][m] - V[s]["curve"] for s in FOUR[1:]]), show=False)
nd = lambda f: np.concatenate([f(V[s], s) for s in FOUR[1:]]); stat("cable-best network of the set/71", nd(lambda v, s: v["cable"] - v[best[s]])); stat("one-best network of the set/71", nd(lambda v, s: v["one"] - v[best[s]]), show=False); stat("cable-ensemble/71", nd(lambda v, s: v["cable"] - v["ensemble"]))
stat("cable-best network of the set/without the 17 design people", np.concatenate([(V[s]["cable"] - V[s][best[s]])[held if s == "neurobolt" else slice(None)] for s in SETS]))

# ------------------------------------------------------------------ the two data sets that had no part in the choice of the gap method
head("17. Missing volumes in NATVIEW and the oddball data together (39 people)")
for k in ("gap2", "gap20", "motion"):
    q = [mo[s] if k == "motion" else PG[s, k] for s in ("natview", "ds000116")]; N[f"gap/two further sets/{k}"] = [round(float(np.concatenate([x[i] for x in q]).mean()), 4) for i in range(4)]; print("  ", k, N[f"gap/two further sets/{k}"])
    for n, i, j in (("both-fMRI alone", 3, 0), ("both-heart", 3, 2), ("both-EEG", 3, 1), ("EEG-fMRI alone", 1, 0), ("heart-fMRI alone", 2, 0), ("EEG-heart", 1, 2)): stat(f"gap {n}/two further sets/{k}", np.concatenate([x[i] - x[j] for x in q]))

head("18. CABLE's features without whitening, four models (V3)")
LV = {k: {s: np.array(v[s]) for s in FOUR} for k, v in J("v3/level_people.json").items()}; TRIPLE = dict(linear=("morlet_est", "level_est", "maps_est"), hidden=("morlet_mlp", "level_mlp", "maps_mlp"), siren=("siren", "siren_level", "siren_m01"), sparcnet=("sparcnet", "sparcnet_level", "sparcnet_m01"))
for s in SETS: assert np.abs(LV["level_est"][s] - V[s]["level"]).max() < 1e-4, s
for g in ("93", "71", "54", "39"):
    f = lambda k: np.concatenate([(LV if k in LV else E7)[k][s] for s in GROUP[g]]); N[f"whitening/r without/{g}"] = {m: round(f(t[1]).mean(), 4) for m, t in TRIPLE.items()}
    for m, (o, l, w) in TRIPLE.items(): stat(f"whitening/{m}, with minus without/{g}", f(w) - f(l), show=g == "93"); stat(f"whitening/{m}, without minus own input/{g}", f(l) - f(o), show=g == "93")
    for n, i, j in (("with minus without", 2, 1), ("without minus own input", 1, 0)): stat(f"whitening/three networks, {n}/{g}", np.mean([f(TRIPLE[m][i]) - f(TRIPLE[m][j]) for m in ("hidden", "siren", "sparcnet")], 0), show=g == "93")

head("19. Trained on six regions without the global signal (V7, Y)")
SF = dict(neurobolt="C1a", ds003768="C3", natview="nat", ds000116="C4"); S6 = {}
for s, a in SF.items():
    q = {k.replace(", six", ""): v for k, v in J(f"v3/six_{a}.json")["r"].items() if k.endswith(", six")}; q = {{"linear": "maps_est", "one hidden layer": "maps_mlp", "siren": "siren_m01", "sparcnet": "sparcnet_m01"}[k]: v for k, v in q.items()}
    if os.path.exists(R + f"y/own_{s}.json"): q.update(J(f"y/own_{s}.json")["r"])
    for k, v in q.items(): assert sorted(map(short, v)) == sorted(U[s]), (s, k); w = {short(u): x for u, x in v.items()}; S6.setdefault(k, {})[s] = np.array([np.mean(w[u]) for u in U[s]])
S6 = {k: v for k, v in S6.items() if len(v) == 4}
for g in ("93", "71", "54", "39", *FOUR):
    q = GROUP.get(g, (g,)); f = lambda k: np.concatenate([S6[k][s] for s in q]); N[f"six/r/{g}"] = {k: round(f(k).mean(), 4) for k in S6}
    if g == "93": print("  ", N["six/r/93"])
    for k in ("maps_mlp", "siren_m01", "sparcnet_m01"): stat(f"six/linear-{k}/{g}", f("maps_est") - f(k), show=g == "93")
    if "cable" in S6:
        own = [k for k in ("siren", "sparcnet", "morlet_mlp") if k in S6]; b6 = {s: max(own, key=lambda k: S6[k][s].mean()) for s in FOUR}; N["six/best"] = b6; stat(f"six/cable-best network/{g}", np.concatenate([S6["cable"][s] - S6[b6[s]][s] for s in q]), show=g in ("93", "71", *FOUR))
        for k in ("siren", "sparcnet", "morlet_mlp", "morlet_est", "siren_m01", "maps_est"): k in S6 and stat(f"six/cable-{k}/{g}", f("cable") - f(k), show=g == "93")
        if "morlet_mlp" in S6 and "morlet_est" in S6: stat(f"six/2x2 features/{g}", (f("maps_mlp") - f("morlet_mlp") + f("maps_est") - f("morlet_est")) / 2, show=g == "93")
        for a, b in (("siren_m01", "siren"), ("sparcnet_m01", "sparcnet"), ("maps_mlp", "morlet_mlp"), ("maps_est", "morlet_est")): b in S6 and stat(f"six/features-own input, {b}/{g}", f(a) - f(b), show=g == "93")
        if "sparcnet" in S6: stat(f"six/features-own input, three networks/{g}", np.mean([f(a) - f(b) for a, b in (("siren_m01", "siren"), ("sparcnet_m01", "sparcnet"), ("maps_mlp", "morlet_mlp"))], 0), show=g == "93")

head("20. Functional connectivity against the mean of the training participants (X), and the folds of BOLDFlow (W)")
CO = {s: J(f"five/connect_{s}.json") for s in FOUR}; co = lambda k, q: np.concatenate([np.array([CO[s]["r"][k][u] if isinstance(CO[s]["r"][k], dict) else CO[s]["r"][k][i] for i, u in enumerate(CO[s]["people"])], float) for s in q])
for g in ("93", *FOUR):
    q = GROUP.get(g, (g,))
    for k in ("template", "CABLE", "UnEBOLT", "CABLE beyond template", "UnEBOLT beyond template"): stat(f"connect/{k}/{g}", co(k, q), test=False, show=g == "93")
    for a, b in (("template", "CABLE"), ("CABLE", "UnEBOLT")): stat(f"connect/{a}-{b}/{g}", co(a, q) - co(b, q), show=g == "93")
BF = J("five/boldflow_folds.json"); N["five/CABLE"] = {k: BF["CABLE/t"][k] for k in ("folds", "as_boldflow", "people")}; N["five/first member"] = {k: BF["first member/t"][k] for k in ("folds", "as_boldflow", "people")}; N["five/connectivity"] = {k: BF[k + "/fc"]["as_boldflow"] for k in ("template", "CABLE", "first member")}; print("  ", N["five/CABLE"], N["five/connectivity"])

# ------------------------------------------------------------------ added after the fourth critical reading of the draft
head("21. What the lead over the networks consists of")
X7 = dict(siren="siren_m01", sparcnet="sparcnet_m01", mel="maps_mlp"); assert all(best[s] in X7 for s in FOUR); PART = {}
for g, q in GROUP.items():
    f = lambda fn: np.concatenate([fn(s) for s in q]); L_ = dict(lead=f(lambda s: V[s]["cable"] - V[s][best[s]]), features=f(lambda s: E7[X7[best[s]]][s] - V[s][best[s]]), type=f(lambda s: V[s]["one"] - E7[X7[best[s]]][s]), averaging=f(lambda s: V[s]["cable"] - V[s]["one"])); assert np.abs(L_["lead"] - L_["features"] - L_["type"] - L_["averaging"]).max() < 1e-9
    for k, v in L_.items(): stat(f"parts of the lead over the best network, {k}/{g}", v, show=g in ("93", "71"))
    i = rng.integers(0, len(L_["lead"]), (20000, len(L_["lead"]))); m = {k: v[i].mean(1) for k, v in L_.items()}; N[f"parts of the lead over the best network, shares/{g}"] = {k: [round(float(z), 4) for z in (L_[k].mean() / L_["lead"].mean(), *np.percentile(m[k] / m["lead"], [2.5, 97.5]))] for k in ("features", "type", "averaging")}
    fx = lambda m_: np.concatenate([E7[m_][s] for s in q]); a, b = mean3(fx, MAP) - mean3(fx, OWN), fx("maps_est") - mean3(fx, MAP); k = rng.integers(0, len(a), (20000, len(a))); sh = a[k].mean(1) / (a + b)[k].mean(1); N[f"share of the features in the linear model's lead over the three networks/{g}"] = [round(float(z), 4) for z in (a.mean() / (a + b).mean(), *np.percentile(sh, [2.5, 97.5]))]
    c = f(lambda s: V[s]["cable"]) - mean3(fx, OWN); stat(f"CABLE minus three networks on their own input/{g}", c, show=g == "93")
    if g in ("93", *FOUR): print("  ", g, "shares over the best network", N[f"parts of the lead over the best network, shares/{g}"], "| of the linear model's lead over three", N[f"share of the features in the linear model's lead over the three networks/{g}"])
for g in ("93", "39", "natview"): f = lambda m: np.concatenate([E7[m][s] for s in GROUP[g]]); stat(f"SIREN and SPaRCNet, features/{g}", (f("siren_m01") + f("sparcnet_m01") - f("siren") - f("sparcnet")) / 2)
w_ = "linear minus one hidden layer on CABLE's features"
for g, q in GROUP.items(): stat(f"exchange/{w_}/{g}", np.concatenate([E7["maps_est"][s] - E7["maps_mlp"][s] for s in q]), show=g != "39"); stat(f"exchange, regions/{w_}/{g}", np.concatenate([E6["maps_est"][s] - E6["maps_mlp"][s] for s in q]), show=g == "93")
for tag in ("body", "body+g7"): stat(f"exchange, {tag} out/{w_}/four sets", np.concatenate([BD[s][tag]["maps_est"] - BD[s][tag]["maps_mlp"] for s in FOUR]))
for g in ("93",):
    f = lambda m: np.concatenate([E7[m][s] for s in GROUP[g]]); stat("linear minus one hidden layer on CABLE's features/93", f("maps_est") - f("maps_mlp")); stat("linear minus one hidden layer on Morlet energies/93", f("morlet_est") - f("morlet_mlp"))

head("22. The heart-rate baseline by data set, on the regions, and with more training data")
M4 = {t: np.mean([o[m] for m in NET if m in o], 0) - o["curve"] for t, o in {**V, **X}.items()}
for t, v in M4.items(): stat(f"mean of the networks-curve/{t}", v)
stat("mean of the networks-curve/93", np.concatenate([M4[s] for s in FOUR])); stat("mean of the networks-curve/71", np.concatenate([M4[s] for s in FOUR[1:]]))
for m in ("ensemble", "cable"): stat(f"{m}-curve/93", np.concatenate([V[s][m] - V[s]["curve"] for s in FOUR]))
for tag in ("g1", "g7"):
    print(f"  six regions, {tag} out:", {s: {m: round(BD[s][tag][m].mean(), 3) for m in ("cable", "siren", "mel", "sparcnet", "unebolt", "curve")} for s in FB})
    for s in FB: N[f"regions, {tag} out/r/{s}"] = {m: round(float(v.mean()), 4) for m, v in BD[s][tag].items()}
    for m in ("cable", *NET, "one"): stat(f"regions, {tag} out/{m}-curve/four sets", np.concatenate([BD[s][tag][m] - BD[s][tag]["curve"] for s in FOUR])); stat(f"regions, {tag} out/{m}-curve/new sites", np.concatenate([BD[s][tag][m] - BD[s][tag]["curve"] for s in NEWS]), show=m == "cable")
CV = {("nat" if s == "natview" else "nb" if s == "neurobolt" else "rest" if s == "ds003768" else "ucl"): {short(u): c for u, c in (zip(U[s], V[s]["curve"]) if s in V else {})} for s in ("natview", "neurobolt", "ds003768")}; cu = J("curves/ucl.json"); CV["ucl"] = dict(zip(map(short, cu["people"]), seven(cu["r"]["kassinopoulos2019"])))
LD = np.array(L["r"]["lodo/maps_est"], float); LD = LD.mean(1) if LD.ndim > 1 else LD; LO = {}
for k, u, x in zip(LP, map(short, L["people"]), LD):
    if k in CV: LO.setdefault(k, []).append((x, CV[k][u]))
n1 = J("newsites_l1.json"); co_ = dict(zip(U["ds000116"], V["ds000116"]["curve"])); LO["odd"] = [(np.mean(x), co_[short(u)]) for u, x in zip(n1["people"], n1["r"]["est"])]
for k, v in LO.items(): v = np.array(v); N[f"trained on all other sets, linear model and curve/{k}"] = [round(float(z), 4) for z in v.mean(0)]; stat(f"trained on all other sets, linear-curve/{k}", v[:, 0] - v[:, 1]); print("     r", N[f"trained on all other sets, linear model and curve/{k}"])
stat("trained on all other sets, linear-curve/UCL and oddball", np.concatenate([np.subtract(*np.array(LO[k]).T) for k in ("ucl", "odd")])); K = J("newsites_k2c_curve.json"); N["oddball as a new site, EEG and heart minus curve"] = K["EEG and heart minus curve"]; print("  oddball as a new site, EEG and heart minus curve:", K["EEG and heart minus curve"])

head("23. The first minutes of a scan")
ST = {s: J(f"start/{s}.json")["people"] for s in ("ds003768", "natview", "ds000116")}; CH = {}
for s, p in ST.items():
    get = lambda who, w: np.array([v[who][w] if v[who][w] is not None else np.nan for v in p.values()], float); a, b, w = (get("base", k) - get("siren", k) for k in ("first3", "after5", "whole")); N[f"start of a scan, r/{s}"] = {who: {k: round(float(np.nanmean(get(who, k))), 4) for k in ("whole", "first3", "after5")} for who in ("base", "siren")}
    for n, d in (("first 3 min", a), ("after 5 min", b), ("after 5 min minus first 3 min", b - a)):
        d = d[np.isfinite(d)]
        if len(d) > 5: stat(f"cable-siren, {n}/{s}", d); CH.setdefault(n, {})[s] = d
stat("cable-siren, after 5 min minus first 3 min/Penn State and NATVIEW", np.concatenate([CH["after 5 min minus first 3 min"][s] for s in ("ds003768", "natview")]))

head("24. The body control: other ways to take it")
for q, sets in {"four sets": FOUR, "new sites": NEWS, **{s: (s,) for s in FB}}.items():
    stat(f"semi-partial, CABLE-best network/{q}", np.concatenate([BD[s]["semi|body"]["cable"] - BD[s]["semi|body"][B2[s]] for s in sets])); stat(f"semi-partial, change of the lead/{q}", np.concatenate([(BD[s]["semi|body"]["cable"] - BD[s]["semi|body"][B2[s]]) - (BD[s]["as measured"]["cable"] - BD[s]["as measured"][B2[s]]) for s in sets]), show=q in ("four sets", "new sites"))
for s in FB:
    for tag, o in (("heart", "other|heart"), ("body", "other|body")): N[f"share of r lost/{tag}/{s}"] = [round(1 - x, 4) for x in boot(BD[s][tag]["cable"], BD[s][o]["cable"])]
    N[f"share of r lost/semi-partial/{s}"] = [round(1 - x, 4) for x in boot(BD[s]["semi|body"]["cable"], BD[s]["as measured"]["cable"])]; print(f"  {s}: lost with heart rate and beat intervals {N[f'share of r lost/heart/{s}'][0]:.2f}, all signals {N[f'share of r lost/body/{s}'][0]:.2f}, removed from the prediction only {N[f'share of r lost/semi-partial/{s}'][0]:.2f}")
for tag in ("body", "g7", "body+g7"):
    bb = {s: max(NET, key=lambda m: BD[s][tag][m].mean()) for s in FB}; N[f"best network of the block/{tag}"] = bb; print("  best network with", tag, "out:", bb)
    for q, sets in {"four sets": FOUR, "new sites": NEWS, **{s: (s,) for s in FB}}.items(): stat(f"CABLE-best network of the same block/{tag}/{q}", np.concatenate([BD[s][tag]["cable"] - BD[s][tag][bb[s]] for s in sets]), show=q != "x")
LQ = C("arms_C1a_loops"); lq = {k: seven(v) for k, v in LQ["r"].items()}; N["wire loops, r"] = {k: round(float(v.mean()), 4) for k, v in lq.items()}; print("  recordings with wire loops:", N["wire loops, r"]); stat("model of the wire loops/12 people", lq["loops"]); stat("single linear model on the EEG minus on the wire loops/12 people", lq["own16"] - lq["loops"])
nb = J("body2/nb.json")["r"]; lu = sorted(nb["loops"]["cable"]); lo_ = sorted(nb["other|loops"]["cable"]); N["CABLE with the wire loops regressed out"] = dict(people=len(lu), as_measured=round(float(np.mean([np.mean(nb["as measured"]["cable"][u]) for u in lu])), 4), loops_out=round(float(np.mean([np.mean(nb["loops"]["cable"][u]) for u in lu])), 4), others_loops_out=round(float(np.mean([np.mean(nb["other|loops"]["cable"][u]) for u in lo_])), 4), others_people=len(lo_)); print("  ", N["CABLE with the wire loops regressed out"])
for s, f in dict(neurobolt="C1a", ds003768="C3", natview="nat").items():
    A, B_ = C(f"delays_{f}"), J(f"v48/delays_{f}_body.json"); BG = J(f"v48/delays_{f}_body+g7.json"); t = np.array(A["delay"]); at0 = int(np.argmin(np.abs(t + .6)))
    for n, Y in (("as measured", A["eeg"]), ("heart rate alone", A["heart"]), ("body out", B_["eeg"]), ("body and global signal out", BG["eeg"])): y = np.nanmean(np.array(Y, float), 1); k = int(np.argmax(y)); N[f"delay/{s}/{n}"] = dict(best=round(float(t[k]), 1), r=round(float(y[k]), 4), share_at_volume=round(float(y[at0] / y[k]), 3), flat=[round(float(t[y >= .95 * y[k]].min()), 1), round(float(t[y >= .95 * y[k]].max()), 1)])
    print("  delay", s, {n: N[f"delay/{s}/{n}"] for n in ("as measured", "heart rate alone", "body out", "body and global signal out")})
RF = json.load(open(R + "../heartcheck/results/refute.json")) if os.path.exists(R + "../heartcheck/results/refute.json") else None
if RF: N["EEG predicts heart rate"] = RF["EEG and heart rate"]["EEG predicts the heart rate, r"]; N["EEG predicts heart rate, by band"] = {k: {b: v[b]["rate"] for b in v} for k, v in RF["heart rate from parts of the EEG"].items()}; print("  EEG predicts heart rate:", N["EEG predicts heart rate"], N["EEG predicts heart rate, by band"])

head("25. The alignment grid once more: which step helps when the other is there")
for n, q in (("four sets", FOUR), ("new sites, one training set", ("ucl_dev", "odd_dev")), ("new sites, two training sets", ("ucl_two", "odd_two")), *((s, (s,)) for s in FOUR)):
    A = {k: np.concatenate([GR[s][k] for s in q]) for k in CELL.values()}; w_ = n in ("four sets", "new sites, one training set", "new sites, two training sets")
    stat(f"grid/running scale after own whitening/{n}", A["own"] - A["fixed"], show=w_); stat(f"grid/running scale after common whitening/{n}", A["popw"] - A["popwfix"], show=w_); stat(f"grid/running scale without whitening/{n}", A["level"] - A["rawhp"], show=w_); stat(f"grid/interaction, own against common whitening/{n}", A["own"] - A["fixed"] - A["popw"] + A["popwfix"], show=w_)
    stat(f"grid/whitening own-none, by set/{n}", (A["own"] + A["fixed"] - A["level"] - A["rawhp"]) / 2, show=not w_); stat(f"grid/own whitening and scale of the training people minus neither/{n}", A["fixed"] - A["rawhp"], show=w_)
ZF = {s: J(f"z/{f}.json")["people"] for s, f in dict(ds003768="C3", ds000116="C4", neurobolt="C1a", natview="nat").items() if os.path.exists(R + f"z/{f}.json")}; ZA = {f"{s}:{u}": v for s, p in ZF.items() for u, v in p.items()}; N["other recordings/people"] = {s: len(p) for s, p in ZF.items()}
for w in ("whole", "first3"):
    N[f"other recordings/r/{w}"] = {a: round(float(np.nanmean([v[a][w] for v in ZA.values() if a in v])), 4) for a in ("level", "popw", "own", "selfw", "othw", "othfix", "strw", "siren")}; print("  ", w, N[f"other recordings/r/{w}"])
    for a, b in (("othw", "popw"), ("own", "othw"), ("selfw", "own"), ("othfix", "own"), ("popw", "strw"), ("othw", "strw"), ("strw", "level"), ("own", "strw"), ("own", "popw")): d = np.array([v[a][w] - v[b][w] for v in ZA.values()], float); d = d[np.isfinite(d)]; stat(f"other recordings/{a}-{b}/{w}", d)
if os.path.exists(R + "size_voltage.json"):
    head("26. The size of a network that starts from the voltage (AA)"); SV = J("size_voltage.json"); wd = SV["weights"]; ks = sorted(SV["r"], key=lambda k: wd[k]); x = np.log10([wd[k] for k in ks]); done = SV["sets"]; N["size on the voltage/sets"] = done
    for g, q in {"all": done, **{s: [s] for s in done}}.items():
        A = {k: np.concatenate([np.array([SV["r"][k][s][u] for u in U[s]]) for s in q]) for k in ks}; Y = np.array([A[k] for k in ks]); N[f"size on the voltage/r/{g}"] = {k: round(float(v.mean()), 4) for k, v in A.items()}; print("  ", g, N[f"size on the voltage/r/{g}"])
        stat(f"size on the voltage/slope per tenfold weights/{g}", ((x - x.mean()) @ (Y - Y.mean(0))) / ((x - x.mean()) ** 2).sum()); stat(f"size on the voltage/widest-narrowest/{g}", A[ks[-1]] - A[ks[0]]); stat(f"size on the voltage/widest-middle/{g}", A[ks[-1]] - A[ks[1]]); stat(f"size on the voltage/narrowest-middle/{g}", A[ks[0]] - A[ks[1]]); bw = max(ks, key=lambda k: A[k].mean()); stat(f"size on the voltage/CABLE-best width/{g}", np.concatenate([V[s]["cable"] for s in q]) - A[bw])

head("27. Each signal on its own: CABLE, the best network of the set, the heart-rate baseline (not fixed in advance)"); BS = {}; GS = ["cuneus", "Heschl's gyrus", "middle frontal gyrus", "precuneus", "putamen", "thalamus", "global signal"]
for s in FOUR:
    a, c = J(f"new_people_{s}.json"), J(f"curves/{s}.json"); k = next(k for k in (best[s] + "2", best[s]) if k in a["r"] and abs(np.mean(a["r"][k]) - V[s][best[s]].mean()) < 2e-4); assert list(map(short, a["people"])) == list(map(short, c["people"]))
    BS[s] = {n: np.array(x, float) for n, x in (("cable", a["r"]["cable"]), ("network", a["r"][k]), ("curve", c["r"]["kassinopoulos2019"]))}; assert abs(BS[s]["cable"].mean() - V[s]["cable"].mean()) < 1e-4 and abs(BS[s]["curve"].mean() - V[s]["curve"].mean()) < 1e-4; N[f"one signal/r/{s}"] = {n: [round(float(z), 4) for z in x.mean(0)] for n, x in BS[s].items()}
for j, g in enumerate(GS): stat(f"one signal/CABLE-best network/{g}", np.concatenate([BS[s]["cable"][:, j] - BS[s]["network"][:, j] for s in FOUR])); stat(f"one signal/CABLE-curve/{g}", np.concatenate([BS[s]["cable"][:, j] - BS[s]["curve"][:, j] for s in FOUR]))

head("28. Folds as units (people of one fold share the trained models; not fixed in advance)"); TF = J("test_folds.json"); TF["neurobolt"] = [[u] for u in U["neurobolt"]]
for a, k in (("CABLE-best network", None), ("one linear model-best network", "one")):
    FD = {s: [float(np.mean([(V[s][k or "cable"] - V[s][best[s]])[list(U[s]).index(u)] for u in g])) for g in TF[s]] for s in FOUR}; assert all(sorted(sum(TF[s], [])) == sorted(U[s]) for s in FOUR)
    stat(f"data sets as units, {a}", np.array([(V[s][k or "cable"] - V[s][best[s]]).mean() for s in FOUR]))
    stat(f"folds as units, {a}/all", np.concatenate([FD[s] for s in FOUR])); stat(f"folds as units, {a}/without the development data", np.concatenate([FD[s] for s in FOUR if s != "neurobolt"])); [stat(f"folds as units, {a}/{s}", np.array(FD[s])) for s in FOUR]

# ------------------------------------------------------------------ added after the fifth critical reading of the draft
head("29. Questions of the fifth critical reading (not fixed in advance unless the log says so)")
def welch(name, a, b):
    """difference of two groups of participants, Welch interval"""
    a, b = np.asarray(a, float), np.asarray(b, float); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); h = tdist.ppf(.975, df) * np.sqrt(va + vb); m = a.mean() - b.mean(); N[name] = dict(mean=round(m, 5), low=round(m - h, 5), high=round(m + h, 5), n=[len(a), len(b)]); print(f"  {name:62s} {m:+.4f} [{m - h:+.4f}, {m + h:+.4f}] {len(a)} and {len(b)} people")
cc4 = lambda f, sets=FOUR: np.concatenate([f(s) for s in sets]); REST, TASK = ("neurobolt", "ds003768"), ("natview", "ds000116")
for m, f in dict(cable=lambda s: V[s]["cable"] - V[s]["curve"], networks=lambda s: M4[s]).items(): welch(f"{m}-curve, closed eyes or drowsy minus films or task", cc4(f, REST), cc4(f, TASK))
S6s = lambda s: S6["cable"][s] - S6[N["six/best"][s]][s]; stat("lead over the best network, regional signals minus seven signals/93", cc4(lambda s: S6s(s) - (V[s]["cable"] - V[s][best[s]])))
G1 = {s: J(f"body2/{FB[s]}.json")["r"] for s in FOUR}
for s in FOUR: N[f"scan length left out of the body control/{s}"] = [len(V[s]["cable"]), len(BD[s]["body"]["cable"])]
RG = {s: {m: np.array([np.mean(v[u][:6]) for u in sorted(v)]) for m, v in dict(cable=G1[s]["g1"]["cable"], siren=G1[s]["g1"]["siren"], mel=G1[s]["g1"]["mel2"], sparcnet=G1[s]["g1"]["sparcnet"]).items()} for s in FOUR}; US = {s: [short(u) for u in sorted(G1[s]["g1"]["cable"])] for s in FOUR}
stat("regional signals: lead over the best network when trained on them minus lead when trained on the signals as measured/92", cc4(lambda s: np.array([S6s(s)[list(U[s]).index(u)] for u in US[s]]) - (RG[s]["cable"] - RG[s][max(("siren", "mel", "sparcnet"), key=lambda m: RG[s][m].mean())])))
for t in ("0-0.02 Hz", "0.02-0.05 Hz", "0.05-0.15 Hz"): stat(f"band {t}, CABLE minus trained heart-rate model/four sets", lead(t, "heart")); [stat(f"band {t}, CABLE minus trained heart-rate model/{s}", lead(t, "heart", sets=(s,)), show=False) for s in FOUR]
for s in SETS: stat(f"unebolt-loud/{s}", V[s]["unebolt"] - V[s]["loud"]); N[f"mean EEG power as a share of CABLE/{s}"] = round(float(V[s]["loud"].mean() / V[s]["cable"].mean()), 4)
print("  mean EEG power as a share of CABLE:", {s: N[f"mean EEG power as a share of CABLE/{s}"] for s in SETS})
for m in ("cable", "siren", "best"): stat(f"body signals alone minus {m}/four sets", cc4(lambda s: BD[s]["as measured"]["all"] - BD[s]["as measured"][B2[s] if m == "best" else m])); stat(f"body signals alone minus {m}/without the development data", cc4(lambda s: BD[s]["as measured"]["all"] - BD[s]["as measured"][B2[s] if m == "best" else m], FOUR[1:]))
two2, one2 = {m: np.concatenate([X["h2"][m], X["k2b"][m]]) for m in ("cable", "siren", "mel", "sparcnet", "curve")}, {m: np.concatenate([X["h1"][m], X["k2a"][m]]) for m in ("cable", "siren", "mel", "sparcnet", "unebolt", "curve")}
for m in ("siren", "mel", "sparcnet"): stat(f"curve-{m}/both sites, trained on two sets", two2["curve"] - two2[m]); stat(f"second training set, {m}/both sites", two2[m] - one2[m])
for m in ("siren", "mel", "sparcnet", "unebolt"): stat(f"curve-{m}/both sites, trained on one set", one2["curve"] - one2[m])
stat("second training set, cable/both sites", two2["cable"] - one2["cable"])
for s, f in dict(neurobolt="C1a", ds003768="C3", natview="nat").items():                                          # best delays, participants drawn again; 1.1 s more than in the files, as in the text (to the start of the volume)
    A, B_, BG = C(f"delays_{f}"), J(f"v48/delays_{f}_body.json"), J(f"v48/delays_{f}_body+g7.json"); t = np.array(A["delay"]) + 1.1; ys = {n: np.array(y, float) for n, y in (("as measured", A["eeg"]), ("body out", B_["eeg"]), ("body and global signal out", BG["eeg"]))}; k = rng.integers(0, ys["body out"].shape[1], (5000, ys["body out"].shape[1])); bd = {}
    for n, y in ys.items(): kk = k if y.shape[1] == k.shape[1] else rng.integers(0, y.shape[1], (5000, y.shape[1])); bd[n] = t[np.argmax(np.nanmean(y[:, kk], 2), 0)]; N[f"best delay, resampled/{s}/{n}"] = [round(float(z), 1) for z in (t[np.argmax(np.nanmean(y, 1))], *np.percentile(bd[n], [2.5, 97.5]))]
    print("  best delay", s, {n: N[f"best delay, resampled/{s}/{n}"] for n in ys})
BM = J("benchmark.json"); PU = {"sub07-scan01": .460, "sub07-scan02": .416, "sub11-scan01": .437, "sub16-scan01": .442, "sub18-scan01": .365, "sub21-scan01": .389}; cb = dict(zip(BM["scans"], np.array(BM["r"]["cable"], float).mean(1) if np.array(BM["r"]["cable"]).shape[0] == 6 else np.array(BM["r"]["cable"], float).mean(0))); dd = {n: cb[n] - PU[n] for n in PU}      # table 3 of the UnEBOLT paper
stat("64 regions, CABLE minus the published UnEBOLT, five participants of its split", [np.mean([v for n, v in dd.items() if n.startswith(u)]) for u in ("sub07", "sub11", "sub16", "sub18", "sub21")], test=False); N["64 regions, CABLE on the six scans"] = {n: round(float(v), 4) for n, v in cb.items()}; print("  ", N["64 regions, CABLE on the six scans"], "ahead in", sum(v > 0 for v in dd.values()), "of 6")
for s in FB:
    if "move" in BD[s] and "other|move" in BD[s]: N[f"share of r lost/move/{s}"] = [round(1 - x, 4) for x in boot(BD[s]["move"]["cable"], BD[s]["other|move"]["cable"])]; print("  lost with head displacement alone", s, N[f"share of r lost/move/{s}"])
bn, bd_ = (np.concatenate([BD[s][t]["cable"] for s in FOUR]) for t in ("body", "other|body")); N["share of r lost/body/92"] = [round(1 - x, 4) for x in boot(bn, bd_)]; print("  lost with the body signals, 92 people:", N["share of r lost/body/92"])
SL_ = {s: J(f"still/{f}.json") for s, f in dict(ds003768="c3", natview="nat", ds000116="c4").items()}; sv = lambda s, m, t: np.array(list(SL_[s]["r"][m][t].values()))
for s in SL_:
    a = "cable" if "cable" in SL_[s]["r"] else "one"; N[f"still volumes/{s}"] = dict(model=a, people=len(sv(s, a, "all")), scans=SL_[s]["scans"], share_of_volumes=round(SL_[s]["share_still"], 3), still={m: round(float(sv(s, m, "still").mean()), 4) for m in SL_[s]["r"]}, all={m: round(float(sv(s, m, "all").mean()), 4) for m in SL_[s]["r"]}, kept=[round(x, 4) for x in boot(sv(s, a, "still"), sv(s, a, "all"))]); print("  still volumes", s, N[f"still volumes/{s}"])
    stat(f"still volumes, {a}-siren/{s}", sv(s, a, "still") - sv(s, "siren", "still")); stat(f"still volumes, same scans over all volumes, {a}-siren/{s}", sv(s, a, "all") - sv(s, "siren", "all"))
for q, sets in {"three sets": tuple(SL_), "Penn State and oddball": ("ds003768", "ds000116")}.items():
    m = "one" if len(sets) == 3 else "cable"; stat(f"still volumes, {m}-siren/{q}", cc4(lambda s: sv(s, m, "still") - sv(s, "siren", "still"), sets)); stat(f"still volumes, same scans over all volumes, {m}-siren/{q}", cc4(lambda s: sv(s, m, "all") - sv(s, "siren", "all"), sets))
AB = {s: J(f"body_plus/{f}.json") for s, f in dict(neurobolt="nb", ds003768="c3", natview="nat", ds000116="c4").items()}; ab = lambda s, m: seven(AB[s]["models"][m]["with_heart"]); a0 = lambda s: seven(AB[s]["heart_alone"])      # what the EEG adds to a model of all recorded body signals, two weights per signal from the other participants
for s in FOUR:
    N[f"EEG added to all body signals/{s}"] = dict(body_alone=round(float(a0(s).mean()), 4), **{m: round(float(ab(s, m).mean()), 4) for m in AB[s]["models"]}); print("  EEG added to all body signals", s, N[f"EEG added to all body signals/{s}"])
    for m in AB[s]["models"]: stat(f"EEG added to all body signals, {m}/{s}", ab(s, m) - a0(s))
for m, sets in dict(cable=("neurobolt", "ds003768", "ds000116"), one=FOUR, siren=FOUR, mel2=("neurobolt", "ds003768", "ds000116")).items(): stat(f"EEG added to all body signals, {m}/{sum(len(a0(s)) for s in sets)}", cc4(lambda s: ab(s, m) - a0(s), sets))
stat("EEG added to all body signals, single linear model minus SIREN/93", cc4(lambda s: ab(s, "one") - ab(s, "siren"))); stat("EEG added to all body signals, CABLE minus SIREN/71", cc4(lambda s: ab(s, "cable") - ab(s, "siren"), ("neurobolt", "ds003768", "ds000116")))
BO = {s: J(f"bodyout/{f}.json")["r"] for s, f in dict(ds003768="C3", ds000116="C4", neurobolt="C1a").items()}; bo = lambda s, m: np.array([BO[s][m][u] for u in sorted(BO[s][m])])      # Part AC: trained on signals without the body
for s in BO: N[f"trained without the body/r/{s}"] = {m: round(float(bo(s, m).mean()), 4) for m in BO[s]}; print("  trained without the body", s, N[f"trained without the body/r/{s}"])
nets_ = {s: [m for m in ("mlp_new", "siren_new") if m in BO[s]] for s in BO}; bb_ = {s: max(nets_[s], key=lambda m: bo(s, m).mean()) for s in BO}; N["trained without the body/best network"] = bb_
for q, sets in {"71": tuple(BO), "49": ("ds003768", "ds000116"), **{s: (s,) for s in BO}}.items():
    for a in ("one_new", "cable_new"):
        if all(a in BO[s] for s in sets):
            stat(f"trained without the body, {a}-best network/{q}", cc4(lambda s: bo(s, a) - bo(s, bb_[s]), sets)); stat(f"trained without the body, {a}-mlp_new/{q}", cc4(lambda s: bo(s, a) - bo(s, "mlp_new"), sets))
            if all("siren_new" in BO[s] for s in sets): stat(f"trained without the body, {a}-siren_new/{q}", cc4(lambda s: bo(s, a) - bo(s, "siren_new"), sets))
    stat(f"trained as measured, one-best network/{q}", cc4(lambda s: bo(s, "one") - np.max([bo(s, m) for m in ("siren", "mel2") if m == max(("siren", "mel2"), key=lambda k: bo(s, k).mean())], 0), sets))
for m, a, b in (("single linear model", "one_new", "one"), ("CABLE", "cable_new", "cable"), ("SIREN", "siren_new", "siren")):
    sets = tuple(s for s in BO if a in BO[s])
    if sets: stat(f"trained without the body minus trained as measured, {m}/{sum(len(bo(s, a)) for s in sets)}", cc4(lambda s: bo(s, a) - bo(s, b), sets))
for a, b in (("own", "level"), ("othw", "level"), ("popw", "level"), ("strw", "level")): stat(f"other recordings, whitening against none, {a}/49", np.array([v[a]["whole"] - v[b]["whole"] for v in ZA.values()], float))
e7 = lambda m: np.concatenate([E7[m][s] for s in FOUR]); stat("CABLE minus SIREN on CABLE's features/93", cc4(lambda s: V[s]["cable"]) - e7("siren_m01")); tr = lambda k: np.concatenate([(LV if k in LV else E7)[k][s] for s in FOUR]); three_ = np.mean([tr(TRIPLE[m][2]) - tr(TRIPLE[m][1]) for m in ("hidden", "siren", "sparcnet")], 0); stat("whitening, three networks minus linear model/93", three_ - (tr("maps_est") - tr("level_est")))
stat("Morlet energies in place of CABLE's features, loss of the linear model/93", e7("maps_est") - e7("morlet_est")); stat("Morlet energies in place of CABLE's features, loss of the MEL network/93", e7("maps_mlp") - e7("morlet_mlp"))

# ------------------------------------------------------------------ one value per person, for the tables and the figures
head("30. Questions of the last two reports of the fifth critical reading (not fixed in advance)")
SZ = J("sizes.json")["people"]; sz = lambda k, c: np.array([SZ[k][c][u][0] for u in sorted(SZ[k][c])], float); assert [short(u) for u in sorted(SZ["morlet_1x256"]["C3"])] == list(U["ds003768"])
stat("MEL network of the later search minus the reported one/Penn State", sz("morlet_1x256", "C3") - V["ds003768"]["mel"]); stat("CABLE minus the MEL network of the later search/Penn State", V["ds003768"]["cable"] - sz("morlet_1x256", "C3")); N["r/ds003768/MEL network of the later search"] = round(float(sz("morlet_1x256", "C3").mean()), 4)
for tau in (10., 20.):      # EEG power with an exponential autocorrelation of this time constant (s), fMRI = power convolved with the usual double-gamma response (peaks at 6 and 16 s, ratio 6): correlation at zero delay in % of the best one
    from scipy.stats import gamma as GA
    dt = .1; t = np.arange(0, 32, dt); hrf = GA.pdf(t, 6) - GA.pdf(t, 16) / 6; lag = np.arange(0, 20, dt); cc_ = np.array([(hrf * np.exp(-np.abs(d - t) / tau)).sum() for d in lag]); N[f"slow power and the delay/{tau:.0f} s"] = dict(share_at_zero=round(float(cc_[0] / cc_.max()), 4), best_delay=round(float(lag[cc_.argmax()]), 1)); print("  slow power", tau, N[f"slow power and the delay/{tau:.0f} s"])
UO = {"NeuroBOLT data, first 11 min": J("une_own/neurobolt.json")["first11"], "Penn State, one other run": J("une_own/ds003768.json")["other1"]}
for k, d in UO.items():
    r_ = {m: seven(v) for m, v in d["r"].items()}; print("  own fMRI for both,", k, {m: round(float(v.mean()), 4) for m, v in r_.items()}); c_ = [m for m in r_ if m.startswith("cable") and m != "cable"][0]; stat(f"own fMRI for both, CABLE-UnEBOLT/{k}", r_[c_] - r_["unebolt_own"]); stat(f"own fMRI, UnEBOLT's gain/{k}", r_["unebolt_own"] - r_["unebolt"])
stat("single linear model minus best network/further two sets", cc4(lambda s: V[s]["one"] - V[s][best[s]], ("natview", "ds000116")))

# 31. sixth reading
for g_, q_ in GROUP.items(): stat(f"exchange/linear model, features minus Morlet/{g_}", np.concatenate([E7["maps_est"][s] - E7["morlet_est"][s] for s in q_]), show=g_ == "39")
OUTS = json.load(open(os.path.join(os.path.dirname(OUT) or ".", "outside_checkerboard.json"))) if os.path.exists(os.path.join(os.path.dirname(OUT) or ".", "outside_checkerboard.json")) else None

PE = dict(tests={s: {k: [round(float(x), 5) for x in v] for k, v in V[s].items()} for s in SETS}, removed={s: {t: {m: [round(float(x), 5) for x in v] for m, v in T.items() if m != "_people"} for t, T in TV[s].items()} for s in TV})
for t, k in dict(h1="ucl_new", k2a="ds000116_new", h2="ucl_new_two", k2b="ds000116_new_two").items(): PE["tests"][k] = {m: [round(float(x), 5) for x in v] for m, v in X[t].items()}
PE["heart"] = {s: {k: [[round(float(x), 5) for x in a], [round(float(x), 5) for x in b]] for k, (a, b) in WH[s].items()} for s in SETS}; PE["gaps"] = {s: {k[1]: [[round(float(x), 5) for x in v] for v in q] for k, q in PG.items() if k[0] == s} for s in ("neurobolt", "ds003768", "natview", "ds000116", "ucl")}
PE["best"] = best; PE["body2"] = {s: {t: {m: [round(float(x), 5) for x in v] for m, v in T.items()} for t, T in BD[s].items() if t in ("as measured", "other|body", "body", "semi|body", "g7", "body+g7", "0-0.02 Hz", "0.02-0.05 Hz", "0.05-0.15 Hz")} for s in BD}; PE["exchange"] = {n: {m: {s: [round(float(x), 5) for x in v] for s, v in d.items()} for m, d in e.items()} for n, e in (("seven", {**E7, **LV}), ("regions", E6), ("six", S6))}; PE["grid"] = {s: {k: [round(float(x), 5) for x in v] for k, v in d.items()} for s, d in GR.items()}; json.dump(PE, open(os.path.join(os.path.dirname(OUT) or ".", "people.json"), "w"))
head("means over all people, 64 regions, and SIREN on the aligned features when NATVIEW was left out")
allp = lambda f: round(float(np.concatenate([f(s) for s in SETS]).mean()), 4); LD = lambda f: json.load(open(R + f)); bn1 = {t: max((k for k in NET if k in X[t]), key=lambda k: X[t][k].mean()) for t in ("h1", "k2a")}
N["means over 93: CABLE, single linear model, best network of each set, heart-rate baseline"] = [allp(lambda s: V[s]["cable"]), allp(lambda s: V[s]["one"]), allp(lambda s: V[s][best[s]]), allp(lambda s: V[s]["curve"])]
N["means over both new sites, trained on the NeuroBOLT data: CABLE, best network"] = [round(float(np.concatenate([X[t][k(t)] for t in ("h1", "k2a")]).mean()), 4) for k in (lambda t: "cable", lambda t: bn1[t])]
N["single linear model at the new sites, trained on the NeuroBOLT data"] = dict(ucl=round(float(X["h1"]["one"].mean()), 4), ds000116=round(float(X["k2a"]["one"].mean()), 4))
r64 = {m: np.concatenate([np.array(LD(f"regions64_{s}.json")["r"][m], float)[:, :64].mean(1) for s in SETS]) for m in ("CABLE", "UnEBOLT")}
N["means over 64 regions/93"] = {m: round(float(v.mean()), 4) for m, v in r64.items()}; stat("64 regions, CABLE-UnEBOLT/93", r64["CABLE"] - r64["UnEBOLT"])
h3 = LD("newsites_h3.json"); iq = [i for i, u in enumerate(h3["people"]) if u.startswith("nat:")]; stat("left-out sets linear-SIREN on the maps/natview", (seven(h3["r"]["linear (CABLE's estimator)"]) - seven(h3["r"]["SIREN on the maps"]))[iq])
print({k: v for k, v in N.items() if k.startswith("means over") or k.startswith("single linear model at the new sites")})
json.dump(N, open(OUT, "w"), indent=0)
