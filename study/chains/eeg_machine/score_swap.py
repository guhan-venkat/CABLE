"""Part D of the protocol: swap test.   python score_swap.py ROOT=SET ...      e.g. /data/out/swap/C1a=C1a /data/out/swap/C3=C3
Reads the grid of swap.py (ROOT/{input}_{readout}) and, where they exist, networks on EEG and on the maps: NETS_{SET}=folder with siren, sparcnet, siren_m01, sparcnet_m01, siren_ea, sparcnet_ea.
r per scan and signal over volumes 12 on, mean of 7, scans averaged inside a person, people as units; t intervals, two-sided sign flips (100,000). OUT=file.json keeps r per person.
NOGLOBAL=1: six regions, after the global signal has been regressed out of the measured regions and the predicted one out of the predicted regions, within the scan."""
import json, os, sys; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model14")]
from cablea import *
from scipy.stats import t as tdist
rng = np.random.default_rng(0)
def flip(d, n=100000):
    d = np.asarray(d, float); s = np.concatenate([(rng.choice([-1., 1.], (10000, len(d))) * d).mean(1) for _ in range(n // 10000)]); return (1 + (np.abs(s) >= abs(d.mean()) - 1e-12).sum()) / (n + 1)
def ci(d): d = np.asarray(d, float); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return d.mean(), d.mean() - h, d.mean() + h
def show(name, d): m, a, b = ci(d); p = flip(d); print(f"  {name:<74s} {m:+.4f} [{a:+.4f}, {b:+.4f}]  p {p:.5f}  {int((np.asarray(d) > 0).sum())}/{len(d)}"); return p
def less(x): x = zs(np.asarray(x, float)); g = x[:, 6:]; return x[:, :6] - g * (x[:, :6] * g).mean(0)
agree = (lambda p, y: corr(less(p), less(y))) if os.environ.get("NOGLOBAL") else corr
R = {}
files = [x for x in sys.argv[1:] if x.endswith(".json")]                     # r per person written earlier with OUT (sets scored on different machines)
for f in files:
    for n, v in json.load(open(f)).items(): R.setdefault(n, {}).update(v)
for x in [x for x in sys.argv[1:] if not x.endswith(".json")]:
    root, set_ = x.split("="); Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}; F = {d.name: d for d in sorted(Path(root).iterdir()) if d.is_dir() and any(d.glob("*.npz"))}; N = os.environ.get(f"NETS_{set_}")
    if N: F.update({d.name: d for d in sorted(Path(N).iterdir()) if d.is_dir() and any(d.glob("*.npz"))})
    for name, d in F.items():
        P = {}
        for f in sorted(d.glob("*.npz")):
            z = np.load(f); P.update({k.split("|")[-1]: z[k] for k in z.files if k.split("|")[-1] in Y})
        if set(P) != set(Y): print(f"{set_} {name}: {len(P)} of {len(Y)} scans, left out"); continue
        q = {}
        for k, p in P.items(): p = p[-len(Y[k]):].astype(float); q.setdefault(k.split("-scan")[0], []).append(agree(p, Y[k]).mean())
        R.setdefault(name, {})[set_] = {f"{set_}:{u}": float(np.mean(v)) for u, v in q.items()}
sets = list(dict.fromkeys([q for v in R.values() for q in v]))
print("\nmean r"); [print(f"  {n:<16s}", *[f"{s} {np.mean(list(R[n][s].values())):.4f} ({len(R[n][s])})" if s in R[n] else f"{s} -" for s in sets]) for n in R]
def arm(n, S): return {u: v for s in S for u, v in R[n][s].items()}
def mean_of(ns, S): A = [arm(n, S) for n in ns]; return {u: float(np.mean([a[u] for a in A])) for u in A[0]}
def diff(a, b): return [a[u] - b[u] for u in a]
has = lambda S, *n: all(x in R and all(s in R[x] for s in S) for x in n)
for S in ([sets] if len(sets) > 1 else []) + [[s] for s in sets]:
    print("\n==", " + ".join(S)); E, M = ("siren", "sparcnet"), ("siren_m01", "sparcnet_m01")
    if has(S, *E, *M): show("D1 networks on the maps minus networks on the EEG (mean of two)", diff(mean_of(M, S), mean_of(E, S))); [show(f"   {a}", diff(arm(b, S), arm(a, S))) for a, b in zip(E, M)]
    if has(S, "maps_est", "maps_mlp", "morlet_est", "morlet_mlp"): show("D2 maps minus Morlet energies (mean of linear and one-layer)", diff(mean_of(("maps_est", "maps_mlp"), S), mean_of(("morlet_est", "morlet_mlp"), S))); [show(f"   {k}", diff(arm(f"maps_{k}", S), arm(f"morlet_{k}", S))) for k in ("est", "ridge", "sgd", "mlp")]
    nets = [n for n in ("maps_mlp", *M) if has(S, n)]
    if has(S, "maps_est") and len(nets) == 3: show("D3 on the maps: linear minus the mean of three networks (equal if inside .02)", diff(arm("maps_est", S), mean_of(nets, S)))
    if has(S, "maps_est"): [show(f"   linear minus {n}", diff(arm("maps_est", S), arm(n, S))) for n in nets + [x for x in ("maps_ridge", "maps_sgd") if has(S, x)]]
    if has(S, "maps_est", "maps_mlp", "fine_est", "fine_mlp"): show("alignment alone: maps minus unaligned (mean of linear and one-layer)", diff(mean_of(("maps_est", "maps_mlp"), S), mean_of(("fine_est", "fine_mlp"), S))); [show(f"   {k}", diff(arm(f"maps_{k}", S), arm(f"fine_{k}", S))) for k in ("est", "ridge", "sgd", "mlp")]
    if has(S, "fine_est", "morlet_est", "fine_mlp", "morlet_mlp"): [show(f"   unaligned fine spectra minus Morlet, {k}", diff(arm(f"fine_{k}", S), arm(f"morlet_{k}", S))) for k in ("est", "mlp")]
    for a, b in (("siren", "siren_ea"), ("sparcnet", "sparcnet_ea")):
        if has(S, a, b): show(f"aligned EEG minus EEG, {a}", diff(arm(b, S), arm(a, S)))
if os.environ.get("OUT"): json.dump(R, open(os.environ["OUT"], "w"), indent=0)
