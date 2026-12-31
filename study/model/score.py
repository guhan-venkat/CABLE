"""Score saved predictions: r per scan and signal (volumes 12 on), mean of 7 signals, scans averaged inside a person, people compared in pairs.
python score.py SET NEW_DIR [people: held|dev|all]"""
import sys; sys.path[:0] = ["/data/code/cable2", "/data/code/bridge009"]
from cablea import *
from scipy.stats import t as tdist, wilcoxon
RNG = np.random.default_rng(0); SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]
def registered(set_):
    """{split: {scan: prediction}} of the registered 12-member CABLE"""
    o = {}
    if set_ in ("C1a", "C1b", "nb_held"):
        for p in (EV / "confirm_ours").glob("loso_*.npz" if set_ != "C1b" else "c1b_*.npz"): z = np.load(p); o[p.stem] = {k: z[k] for k in z.files if "|" not in k}
    elif set_ == "C3" and not (EV / "rev2/ext/v26___m01.npz").exists(): pass      # the registered predictions belong to the first cleaning of these runs
    elif set_ == "C3":
        Z = [np.load(EV / f"rev2/ext/v26___{m}.npz") for m in ALL]
        for k in Z[0].files: s, n = k.split("|"); o.setdefault(s, {})[n] = np.mean([zs(z[k].astype(float)) for z in Z], 0)
    elif set_ == "dgdev": Z = [np.load(f"/data/out/registered_dg/{m}.npz") for m in ALL]; o["all"] = {k: np.mean([z[k] for z in Z], 0) for k in Z[0].files}
    elif set_ == "C3sleep" and Path("/data/out/registered_sleep/m01.npz").exists(): Z = [np.load(f"/data/out/registered_sleep/{m}.npz") for m in ALL]; o["all"] = {k: np.mean([z[k] for z in Z], 0) for k in Z[0].files}
    return o
def one(p, y): p = p.astype(float); p = p if p.ndim == 3 else p[None]; assert p.shape[1] == len(y), (p.shape, len(y)); return np.mean([corr(q, y) for q in p], 0)      # a control holds one prediction per donor scan: r is averaged over donors
def per_scan(P, Y): return {(s, n): one(p, Y[n]) for s, d in P.items() for n, p in d.items() if n in Y}
def people(R):
    d = {}
    for (s, n), v in R.items(): d.setdefault(n.replace("sleep_", "").split("-scan")[0], {}).setdefault(n, []).append(v)
    return {u: np.mean([np.mean(v, 0) for v in x.values()], 0) for u, x in d.items()}
def pair(a, b, lab):
    U = sorted(set(a) & set(b)); d = np.array([a[u].mean() - b[u].mean() for u in U]); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); ci = [float(d.mean() - h), float(d.mean() + h)]; sf = np.abs((RNG.choice([-1, 1], (20000, len(d))) * d).mean(1)); p = (1 + (sf >= abs(d.mean())).sum()) / 20001
    q = np.array([a[u] - b[u] for u in U]).mean(0); print(f"  {lab}: {np.mean([a[u].mean() for u in U]):.4f} vs {np.mean([b[u].mean() for u in U]):.4f}  diff {d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  p {p:.4f}  better in {(d>0).sum()}/{len(d)} | by signal " + " ".join(f"{t} {x:+.3f}" for t, x in zip(SIG, q))); return dict(lab=lab, n=len(U), a=float(np.mean([a[u].mean() for u in U])), b=float(np.mean([b[u].mean() for u in U])), diff=float(d.mean()), ci=ci, p=float(p), person={u: float(x) for u, x in zip(U, d)})
if __name__ == "__main__":
    set_, new = sys.argv[1], sys.argv[2]; who = sys.argv[3] if len(sys.argv) > 3 else "all"; Y = {r["run"]: zs(r["Ynb"][FIRST:].astype(np.float64)) for r in runs_of(set_, ["cf2"])}; N, S0, M1, CT = {}, {}, {}, {c: {} for c in ("sham", "swap", "level")}
    for p in sorted(Path(new).glob("*.npz")): z = np.load(p); N[p.stem] = {k[4:]: z[k] for k in z.files if k.startswith("ens|")}; S0[p.stem] = {k[8:]: z[k] for k in z.files if k.startswith("nostate|")}; [CT[c].update({p.stem: {k[len(c) + 1:]: z[k] for k in z.files if k.startswith(c + "|")}}) for c in CT]; M1[p.stem] = {k[4:]: z[k] for k in z.files if k.startswith("m01|")}
    keep = lambda d: {u: v for u, v in d.items() if who == "all" or (u in HELD) == (who == "held")}
    a, b = keep(people(per_scan(N, Y))), keep(people(per_scan(S0, Y))); print(set_, who, len(a), "people,", sum(len(v) for v in N.values()), "scan predictions"); out = [pair(a, b, "with alertness vs same model without it")]; reg = registered(set_)
    if set_ == "C1b": reg = {s: d for s, d in reg.items() if s in N}      # the same splits on both sides
    if not reg: print("  NO REGISTERED COMPARATOR here for", set_, "- use the predictions written by jne/fair/corrected.py")
    if set_ == "nb_held": print("  note: the registered predictions for these five come from 21 training people, the new model's from 17")
    C = {c: keep(people(per_scan(v, Y))) for c, v in CT.items() if any(v.values())}
    if "sham" in C: out.append(pair(C["sham"], b, "another scan's alertness (mean over donors) vs without"))
    if "swap" in C: out.append(pair(a, C["swap"], "own alertness vs own average with another scan's changes"))
    if "level" in C: out.append(pair(a, C["level"], "own alertness vs its own running average"))
    out.append(pair(a, keep(people(per_scan(M1, Y))), "12-member average vs its first member alone"))
    if reg: c = keep(people(per_scan(reg, Y))); out += [pair(a, c, "with alertness vs registered CABLE"), pair(b, c, "new estimator without alertness vs registered CABLE")]
    json.dump(out, open(f"/data/out/score_{set_}_{who}_{Path(new).name}.json", "w"))
