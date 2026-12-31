"""Descriptions beside the locked tests: gain of every model on UCL when the ds003768 people join the training (H2 minus H1), r of every seed of the networks, the epoch each run stopped at.
    python extras.py PRED [folder with lodo_people.json and swap_people.json]          (hub, after score.py)"""
import json, sys; from pathlib import Path
import numpy as np
from scipy.stats import t as T
root = Path(sys.argv[1]); A, B = [json.load(open(root / f"results/newsites_{h}.json")) for h in ("h1", "h2")]; ci = lambda d: T.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
print("UCL, trained on NeuroBOLT + ds003768 rest minus trained on NeuroBOLT alone (same 16 people)")
for k in A["r"]:
    if k in B["r"]: d = np.mean(B["r"][k], 1) - np.mean(A["r"][k], 1); print(f"  {k:40s} {d.mean():+.4f} [{d.mean() - ci(d):+.4f}, {d.mean() + ci(d):+.4f}]  higher in {(d > 0).sum()}/{len(d)}")
Y = {f"ucl:sub{f.stem[4:6]}-scan01": np.load(f)["Ynb"][12:].astype(float) for f in sorted(Path("/data/evidence/ucl/cache3").glob("*.npz"))}; r = lambda P: float(np.mean([np.mean([np.corrcoef(P[n][:, j], y[:, j])[0, 1] for j in range(7)]) for n, y in Y.items()]))
print("each seed on its own (the average of the three predictions is what is tested)")
for net in ("siren", "sparcnet"):
    for h in ("h1", "h2"): print(f"  {net:9s} {h}: " + "  ".join(f"seed {s} {r(np.load(root / f'nets/{net}_s{s}/new_{h}.npz')):.4f} (epoch {json.load(open(root / f'nets/{net}_s{s}/new_{h}.json'))['best_epoch']})" for s in (42, 2026, 114514)) + f"  | average {r(np.load(root / f'nets/{net}/new_{h}.npz')):.4f}")
E = sorted((root / "nets_h3").glob("*_m01_s*/h3_*.json"))
if E: print("H3: epoch each run stopped at"); [print(f"  {n:13s} " + "  ".join(f"{d}: " + "/".join(str(json.load(open(root / f'nets_h3/{n}_s{s}/h3_{d}.json'))['best_epoch']) for s in (42, 2026, 114514)) for d in ("nb", "rest", "dg", "ucl", "nat"))) for n in ("siren_m01", "sparcnet_m01")]
print("exact two-sided sign-flip p over all 65,536 patterns (score.py draws 100,000)"); S = 1 - 2 * ((np.arange(1 << 16)[:, None] >> np.arange(16)) & 1).astype(float)
for h, J in (("h1", A), ("h2", B)):
    for k in J["r"]:
        if k != "CABLE": d = np.mean(J["r"]["CABLE"], 1) - np.mean(J["r"][k], 1); print(f"  {h} CABLE minus {k:40s} drawn {J['minus'][k]['p']:.5f}  exact {np.mean(np.abs(S @ d / 16) >= abs(d.mean()) - 1e-12):.5f}")
if (root / "results/newsites_h3.json").exists():
    run = Path("/data/lodo/run"); print("H3 scrambled: every prediction against a run of the next person of the same set (shorter length of the two, people as units)")
    for name, at in (("linear", run / "pred/lodo/maps_est"), ("SIREN on the maps", root / "nets_h3/siren_m01"), ("SPaRCNet on the maps", root / "nets_h3/sparcnet_m01")):
        v = {}
        for d in ("nb", "rest", "dg", "ucl", "nat"):
            P = np.load(at / (f"{d}.npz" if name == "linear" else f"h3_{d}.npz")); T3 = {f"{d}:{f.name[:-9]}": np.load(f)["Y"].astype(float) for f in sorted((run / "in/maps" / d).glob("*.meta.npz"))}; who = sorted({n.split("-scan")[0] for n in T3}); of = {w: [n for n in T3 if n.split("-scan")[0] == w] for w in who}
            for i, w in enumerate(who):
                o = of[who[(i + 1) % len(who)]]; x = []
                for j, n in enumerate(of[w]): p, y = P[n], T3[o[j % len(o)]]; L = min(len(p), len(y)); x.append(np.mean([np.corrcoef(p[:L, q], y[:L, q])[0, 1] for q in range(7)]))
                v[w] = np.mean(x)
        x = np.array(list(v.values())); print(f"  {name:22s} {x.mean():+.4f} [{x.mean() - ci(x):+.4f}, {x.mean() + ci(x):+.4f}]  {len(x)} people")
if len(sys.argv) > 2:                                                                          # folder with copies of ../results/lodo_people.json and swap_people.json
    L, S, H = [json.load(open(f)) for f in (f"{sys.argv[2]}/lodo_people.json", f"{sys.argv[2]}/swap_people.json", root / "results/newsites_h3.json")]
    lin = {p: np.mean(r) for p, r in zip(H["people"], H["r"]["linear (CABLE's estimator)"])}; net = {p: np.mean([np.mean(H["r"][k][i]) for k in ("SIREN on the maps", "SPaRCNet on the maps")]) for i, p in enumerate(H["people"])}
    print("H3, linear estimator person by person against lodo_people.json: largest difference %.1e" % max(abs(lin[p] - np.mean(r)) for p, r in zip(L["people"], L["r"]["lodo/maps_est"]))); G = []
    say = lambda d: f"{d.mean():+.4f} [{d.mean() - ci(d):+.4f}, {d.mean() + ci(d):+.4f}]"; print("linear minus the mean of the two networks on the maps, same people: familiar sets (part D) | whole set left out (H3) | difference")
    for s, d in (("C1a", "nb"), ("C3", "rest")):
        v = lambda k: {q.split(":")[1]: np.mean(x) for q, x in S[k][s].items()}; a, b, c = v("maps_est"), v("siren_m01"), v("sparcnet_m01"); G.append(np.array([[a[p] - (b[p] + c[p]) / 2, lin[f"{d}:{p}"] - net[f"{d}:{p}"]] for p in a])); print(f"  {d:5s} {len(a)} people  {say(G[-1][:, 0])} | {say(G[-1][:, 1])} | {say(G[-1][:, 1] - G[-1][:, 0])}")
    G = np.concatenate(G); print(f"  both  {len(G)} people  {say(G[:, 0])} | {say(G[:, 1])} | {say(G[:, 1] - G[:, 0])}")
    one = {k: {p: np.mean(r) for p, r in zip(L["people"], L["r"][f"lodo/{k}"])} for k in ("maps_mlp", "maps_mlps")}; Q = sorted(lin); print("the one-layer network of part F, same splits, inputs and people (from lodo_people.json; mlps: number of epochs chosen for new sets)")
    for k, o in one.items(): print(f"  {k:9s} r {np.mean(list(o.values())):.4f} | linear minus it {say(np.array([lin[q] - o[q] for q in Q]))} | it minus the mean of SIREN and SPaRCNet {say(np.array([o[q] - net[q] for q in Q]))}, ahead in {sum(o[q] > net[q] for q in Q)}/{len(Q)}")
