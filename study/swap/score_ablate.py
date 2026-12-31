"""One ingredient at a time (ablate.py): what is lost, person by person.   python score_ablate.py ROOT=SET[:held|dev] ... [people.json ...] [OUT=file.json]
r per scan and signal over volumes 12 on, mean of 7, scans averaged inside a person; base minus variant; two-sided sign flip, 95% t interval over people. Files written with OUT can be read again, so that sets from two machines can be pooled."""
import json, os, sys; from pathlib import Path
sys.path[:0] = [os.environ.get("MODEL", "/data/code/model14")]
from cablea import *
from scipy.stats import t as tdist
rng = np.random.default_rng(0)
def flip(d, n=100000): d = np.asarray(d, float); s = np.concatenate([(rng.choice([-1., 1.], (10000, len(d))) * d).mean(1) for _ in range(n // 10000)]); return (1 + (np.abs(s) >= abs(d.mean()) - 1e-12).sum()) / (n + 1)
NAMES = dict(noalign="no alignment to the person's own past", nospec="without the aligned spectra", nocov="without the band covariances", bands5="five bands in place of 22", lag8="8 s of EEG in place of 24", lag16="16 s of EEG in place of 24", rough="lags not smoothed", nodev="no deviations of training people", k160="160 components in place of 40", popscale="scores scaled by the training people only", nostate="without the alertness term")
R, out = {}, [x[4:] for x in sys.argv[1:] if x.startswith("OUT=")]
for x in [x for x in sys.argv[1:] if not x.startswith("OUT=")]:
    if x.endswith(".json"):
        for v, q in json.load(open(x)).items(): R.setdefault(v, {}).update(q)
        continue
    root, set_ = x.split("="); set_, _, who = set_.partition(":"); Y = {r["run"]: (r["sub"], r["Ynb"][FIRST:].astype(float)) for r in runs_of(set_, ["cf2"]) if not who or (r["sub"] in HELD) == (who == "held")}
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for key, nm in (("ens", d.name),) + ((("nostate", "nostate"),) if d.name == "base" else ()):
            q = {}
            for f in sorted(d.glob("*.npz")):
                z = np.load(f)
                for k in z.files:
                    if k.startswith(key + "|") and k.split("|")[1] in Y: s, y = Y[k.split("|")[1]]; q.setdefault(f"{set_}:{s}", {}).setdefault(k.split("|")[1], []).append(corr(z[k].astype(float), y).mean())
            if sum(len(v) for v in q.values()) != len(Y): print(f"{set_} {nm}: {sum(len(v) for v in q.values())} of {len(Y)} scans, left out"); continue
            R.setdefault(nm, {}).update({u: float(np.mean([np.mean(w) for w in v.values()])) for u, v in q.items()})
sets = list(dict.fromkeys(u.split(":")[0] for u in R["base"]))
for S in ([sets] if len(sets) > 1 else []) + [[s] for s in sets]:
    b = {u: v for u, v in R["base"].items() if u.split(":")[0] in S}; print("==", " + ".join(S), len(b), "people, all ingredients", round(np.mean(list(b.values())), 4))
    for v in sorted((v for v in R if v != "base" and set(b) <= set(R[v])), key=lambda v: np.mean([R[v][u] for u in b])): d = np.array([R[v][u] - b[u] for u in b]); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); print(f"  {NAMES.get(v, v):44s} {np.mean([R[v][u] for u in b]):.4f}  {d.mean():+.4f} [{d.mean()-h:+.4f}, {d.mean()+h:+.4f}]  worse in {int((d < 0).sum())}/{len(d)}  p {flip(d):.5f}")
if out: json.dump(R, open(out[0], "w"))
