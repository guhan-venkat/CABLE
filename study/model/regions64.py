"""All 64 regions (DiFuMo-64) and the global signal, CABLE against UnEBOLT, people left out.
    python regions64.py targets [C3|C4]                           writes EV/{ds003768,ds000116}/y65/{run}.npy from FMRI2 (filter and scaling as for the seven signals) and checks them against Ynb; NAMES65: file with the names of the regions. NATVIEW: SET C3 with its own EVIDENCE and FOLDS, FMRI2 = its folder of {run}.npz
    python regions64.py score C1a|C3|C4 CABLE_DIR UNEBOLT_DIR OUT.json
r per scan and signal from volume 12 on, scans averaged inside a person; mean over the 64 regions per person, and mean over people per region. Second pass: the global signal regressed out inside each scan, the measured one from the
measured regions and each model's own prediction of it from its predicted regions. t intervals and two-sided sign flips over people."""
import json, os, sys; from pathlib import Path
import numpy as np
from cablea import EV, FIRST, runs_of, zs
FM = Path(os.environ.get("FMRI2", "/data/fmri2")); SEVEN = [59, 44, 57, 53, 24, 46, 64]                                          # columns of the seven signals among the 65
def targets(set_="C3"):
    from scipy.signal import butter, filtfilt
    tr, folder = dict(C3=(2.1, "ds003768"), C4=(2.0, "ds000116"))[set_]; b, a = butter(N=5, Wn=.15 / (.5 / tr), btype="low"); ref = Path(os.environ.get("NAMES65", EV / "y65/names.txt")); names = ref.read_text().split("\n"); low = lambda q: [str(x).strip().lower().replace("'", "’") for x in q if str(x).strip()]; out = EV / folder / "y65"; out.mkdir(exist_ok=True); worst = 1.
    for r in runs_of(set_, ["cf2"]):
        s, k = r["run"].split("-scan"); one = FM / f"{r['run']}.npz"; z = np.load(one if one.exists() else FM / (f"rest/sub-{s[3:]}-run{int(k)}.npz" if set_ == "C3" else f"oddball/{r['run']}.npz")); n = len(r["Ynb"]); keep = [i for i, q in enumerate(z["roi_names"]) if q != "global signal"]; have = low(z["roi_names"][keep]); assert len(keep) == 65
        assert len(low(names)) >= 64 and low(names)[:64] == have[:64], ("order of the regions differs", [(x, y) for x, y in zip(low(names), have) if x != y][:4])
        Y = filtfilt(b, a, z["roi"][:n, keep].astype(float).T, axis=1).T; Y -= Y.mean(0); Y /= np.quantile(np.abs(Y), .95, axis=0) + 1e-8; worst = min(worst, min(np.corrcoef(Y[FIRST:, j], r["Ynb"][FIRST:, i])[0, 1] for i, j in enumerate(SEVEN))); np.save(out / f"{r['run']}.npy", Y.astype(np.float32))
    print("targets written; lowest r of the seven signals with the targets used so far:", round(float(worst), 6))
def corr(a, b): return (zs(a) * zs(b)).mean(0)
def out_global(Y): g = zs(Y[:, -1:]); X = zs(Y[:, :-1]); return X - g * (g * X).mean(0)
def score(set_, cable, une, out):
    from scipy.stats import t as T
    os.environ["TARGETS"] = "65"; rng = np.random.default_rng(0); runs = {r["run"]: r for r in runs_of(set_, ["cf2"])}; P = {"CABLE": {}, "UnEBOLT": {}}
    for f in sorted(Path(cable).glob("*.npz")): z = np.load(f); P["CABLE"].update({k.split("|")[1]: z[k] for k in z.files if k.startswith("ens|")})
    for f in sorted(Path(une).glob("*.npz")):
        z = np.load(f)
        P["UnEBOLT"].update({k.split("|")[1]: z[k] for k in z.files if k.startswith("test|") and k.endswith("|p")})      # volumes 8 on, 65 outputs in the order of names.txt
    R, res = {}, {}
    for m, D in P.items():
        assert set(D) >= set(runs), (m, len(D), len(runs), sorted(set(runs) - set(D))[:4]); q = {}
        for n, r in runs.items(): y = r["Ynb"][FIRST:].astype(float); p = np.asarray(D[n], float)[-len(y):]; assert p.shape == y.shape, (m, n, p.shape, y.shape); q.setdefault(r["sub"], []).append(np.r_[corr(p, y), corr(out_global(p), out_global(y))])
        R[m] = np.array([np.mean(q[u], 0) for u in sorted(q)]); U = sorted(q)
    def ci(d): h = T.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); f = np.concatenate([(rng.choice([-1., 1.], (5000, len(d))) * d).mean(1) for _ in range(20)]); return dict(mean=float(d.mean()), low=float(d.mean() - h), high=float(d.mean() + h), up=int((d > 0).sum()), n=len(d), p=float((1 + (abs(f) >= abs(d.mean()) - 1e-12).sum()) / 100001))
    for name, c in (("64 regions", slice(0, 64)), ("64 regions, global signal removed", slice(65, 129))):
        a, b = R["CABLE"][:, c], R["UnEBOLT"][:, c]; d = ci((a - b).mean(1)); reg = (a - b).mean(0); res[name] = dict(cable=ci(a.mean(1)), unebolt=ci(b.mean(1)), difference=d, regions_ahead=int((reg > 0).sum()), regions_significant=int(sum(T.sf(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), len(x) - 1) * 2 * 64 < .05 and x.mean() > 0 for x in (a - b).T)), lowest_region=float(reg.min()), above_zero=int((a.mean(0) > 0).sum()))
        print(f"{set_} {name}: CABLE {a.mean():.4f}, UnEBOLT {b.mean():.4f}, difference {d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}] p {d['p']:.5f}, {d['up']}/{d['n']} people; ahead in {res[name]['regions_ahead']} of 64 regions ({res[name]['regions_significant']} after Bonferroni), smallest {reg.min():+.4f}; best regions of CABLE {np.sort(a.mean(0))[-3:].round(3)}, worst {np.sort(a.mean(0))[:3].round(3)}")
    s = R["CABLE"][:, SEVEN].mean(); print(f"the seven signals from this fit: CABLE {s:.4f}, UnEBOLT {R['UnEBOLT'][:, SEVEN].mean():.4f}")
    json.dump(dict(set=set_, people=U, names=(EV / "y65/names.txt").read_text().split("\n"), r={m: v.round(4).tolist() for m, v in R.items()}, tests=res), open(out, "w"))
if __name__ == "__main__": targets(*sys.argv[2:3]) if sys.argv[1] == "targets" else score(*sys.argv[2:6])
