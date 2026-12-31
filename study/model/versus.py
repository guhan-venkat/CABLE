"""Models against each other on the same unseen people.   python versus.py SET [all|dev|held] NAME=KIND:PATH ...
The first model is compared with every other one: paired over people, 95% t interval, two-sided sign flip, Holm over the list.
r per scan and signal (volumes 12 on), mean of 7 signals, repeated splits and scans averaged inside a person, then people. A scan and split count only when every model has them.
KIND   cable:DIR (cablea.py)   nostate:DIR (the same without alertness)   fair:DIR:MODEL (../fair/corrected.py)   net:DIR (../fair/nets.py)   une:DIR[,DIR2] (UnEBOLT, 65 outputs; two folders: average of two trainings)   nbjson:DIR (NeuroBOLT)
       scores:FILE:METHOD  saved scores instead of predictions (one JSON line per split: split, method, per_scan = {scan: r of the 7 signals})
OUT=file.json writes r per person, signal and model."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from score_personal import *
ROI = ["cuneus", "heschl", "mfg_anterior", "precuneus_anterior", "putamen", "thalamus", "global_clean"]; SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; person = lambda n: n.replace("sleep_", "").split("-scan")[0]
SEVEN = [59, 44, 57, 53, 24, 46, 64]                                         # places of the seven signals among UnEBOLT's 65 outputs (une_prep.py prints them)
def read(kind, Y):
    """{(split, scan): prediction, volumes 12 to the end x 7}"""
    k, _, path = kind.partition(":"); P = {}
    if k in ("cable", "nostate", "m01"):                                          # m01: the first member alone, with the alertness strength that the whole ensemble picked (0 in ds000116 and NATVIEW)
        for f in sorted(Path(path).glob("*.npz")): z = np.load(f); P |= {(f.stem, n.split("|")[1]): z[n] for n in z.files if n.startswith({"cable": "ens|", "nostate": "nostate|", "m01": "m01|"}[k])}
    elif k == "fair":
        d, m = path.split(":")
        for f in sorted(Path(d).glob(f"{m}_v26_*.npz")): z = np.load(f); P |= {(f.stem[len(m) + 5:], n[2:]): z[n] for n in z.files if n.startswith("p|")}
    elif k == "net":
        for f in sorted(Path(path).glob("*.npz")): z = np.load(f); s = f.stem.split("_", 1)[1] if f.stem.split("_")[0] in ("nb", "c3", "c4", "ucl") and "_" in f.stem else f.stem; P |= {(s, n): z[n] for n in z.files}
    elif k == "une":
        Q = []
        for d in path.split(","):
            q = {}
            for f in sorted(Path(d).glob("*.npz")): z = np.load(f); q |= {(f.stem, n.split("|")[1]): z[n][:, SEVEN] for n in z.files if n.startswith("test|") and n.endswith("|p")}
            Q.append(q)
        P = {i: np.mean([zs(q[i].astype(float)) for q in Q], 0) if len(Q) > 1 else Q[0][i] for i in Q[0] if all(i in q for q in Q)}
    elif k == "nbjson":
        for f in sorted(Path(path).glob(f"*__{ROI[0]}.json")):
            s = f.name.split("__")[0]; J = [json.loads((f.parent / f"{s}__{q}.json").read_text()) for q in ROI if (f.parent / f"{s}__{q}.json").exists()]
            if len(J) == 7: P |= {(s, n): np.stack([np.array(j[n]["p"], float) for j in J], 1) for n in J[0]}
    elif k == "scores":
        f, m = path.rsplit(":", 1); return {(d["split"].replace("loso_", ""), n): np.array(v, float)[None] for d in map(json.loads, open(f)) if d["method"] == m for n, v in d["per_scan"].items() if n in Y}
    else: raise SystemExit("unknown kind " + k)
    out = {}
    for (s, n), p in P.items():
        s = s.replace("loso_", "")
        if n in Y: N = len(Y[n]); assert len(p) >= N, (kind, s, n, len(p), N); out[s, n] = np.asarray(p, float)[-N:]
    return out
def main():
    set_ = sys.argv[1]; who = sys.argv[2] if sys.argv[2] in ("all", "dev", "held") else "all"; args = [a for a in sys.argv[2:] if "=" in a]; Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}; M = {a.split("=", 1)[0]: read(a.split("=", 1)[1], Y) for a in args}
    ids = set.intersection(*[set(m) for m in M.values()]); ids = sorted(i for i in ids if who == "all" or (person(i[1]) in HELD) == (who == "held")); U = sorted({person(n) for _, n in ids}); R = {}
    print(f"{set_} {who}: {len(U)} people, {len({n for _, n in ids})} scans, {len({s for s, _ in ids})} splits; scans per model: " + ", ".join(f"{k} {len(m)}" for k, m in M.items()))
    for k, m in M.items():
        d = {}
        for s, n in ids: d.setdefault(person(n), {}).setdefault(n, []).append(m[s, n][0] if len(m[s, n]) == 1 else corr(m[s, n], Y[n]))
        R[k] = np.array([np.mean([np.mean(v, 0) for v in d[u].values()], 0) for u in U])
    ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); a = next(iter(R)); rows = []
    for k, r in R.items(): m = r.mean(1); print(f"  {k:22s} r {m.mean():.4f} [{m.mean() - ci(m):.4f}, {m.mean() + ci(m):.4f}]   " + " ".join(f"{t} {x:.3f}" for t, x in zip(SIG, r.mean(0))))
    for k in list(R)[1:]: d = R[a].mean(1) - R[k].mean(1); rows.append([k, d, flip(d)])
    o = np.argsort([x[2] for x in rows]); h, top = {}, 0
    for i, j in enumerate(o): top = max(top, min(1, rows[j][2] * (len(rows) - i))); h[rows[j][0]] = top
    for k, d, p in rows: print(f"  {a} minus {k:22s} {d.mean():+.4f} [{d.mean() - ci(d):+.4f}, {d.mean() + ci(d):+.4f}]  p {p:.5f}  Holm {h[k]:.5f}  better in {(d > 0).sum()}/{len(d)} | " + " ".join(f"{t} {x:+.3f}" for t, x in zip(SIG, (R[a] - R[k]).mean(0))))
    if os.environ.get("OUT"): json.dump(dict(set=set_, people=U, signals=SIG, r={k: v.tolist() for k, v in R.items()}), open(os.environ["OUT"], "w"))
if __name__ == "__main__": main()
