"""Everything the checks need, without fitting: runs, targets, beats, saved predictions, and the heart weights of the saved models, recovered from them.

saved prediction with the own heart      e = E + H(own) W
saved prediction with another heart      o = E + H(other) W        so  e - o = (H(own) - H(other)) W : least squares gives W exactly (40 numbers a signal, thousands of volumes)
Then E = e - H(own) W is the EEG part of the same model, and any changed heart input H' gives the prediction E + H' W with the same weights."""
import os, sys, json
from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(k, "1")
SETS = {
 "held": dict(ev="/data/evidence", folds="/data/code/bridge009/results", set="nb_held", key="ens", d0="/data/out/c/held_tv", d1="/data/out/g/held", machine="hub"),
 "nat": dict(ev="/data/lodo/ev", folds="/data/lodo/folds", set="CV8:nat", key="ens", d0="/data/out/g/nat0", d1="/data/out/g/nat", alone="/data/out/g/alone_nat", machine="hub"),
 "ucl": dict(ev="/data/evidence4", folds="/data/folds2", set="ZS:nb+rest>ucl", key="nostate", d0="/data/out/c/ZS_ucl", d1="/data/out/g/ucl", alone="/data/out/g/alone_ucl", machine="cpu2"),
 "rest": dict(ev="/data/evidence4", folds="/data/folds2", set="C3", key="ens", d0="/data/out/c/C3_tv", d1="/data/out/h17/C3_tv", alone="/data/out/g/alone_C3", machine="cpu2"),
 "dev": dict(ev="/data/evidence", folds="/data/code/bridge009/results", set="C1a", key="ens", d0="/data/out/c/C1a_tv", d1="/data/out/h/C1a_dev", alone="/data/out/g/alone_C1a", machine="hub"),
}
OUT = Path("/data/out/heartcheck/refute")
def setup(name):
    s = SETS[name]; os.environ["EVIDENCE"] = s["ev"]; os.environ["FOLDS"] = s["folds"]; os.environ.pop("HEART", None); os.environ.pop("AHEAD", None); sys.path[:0] = ["/data/code/model18"]; return s
def tint(v):
    import numpy as np; from scipy.stats import t as T
    v = np.asarray(v, float); h = T.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return [round(float(x), 4) for x in (v.mean(), v.mean() - h, v.mean() + h)] + [int((v > 0).sum()), len(v)]
def show(v): m, a, b, k, n = tint(v); return f"{m:+.4f} [{a:+.4f}, {b:+.4f}] {k}/{n}"
class Data:
    """runs (without the EEG features), and per test run: y, e0 (no heart), e1 (heart), o1 (other heart), E (EEG part of the heart model), H (own heart input), split"""
    def __init__(self, name, only_test=False):
        s = setup(name); self.name, self.s = name, s
        import numpy as np, cablea as c, heart as h
        self.c, self.h = c, h; runs = c.runs_of(s["set"], ["cf2"])
        if name != "held" and name != "dev": pass
        for r in runs: r["alert"] = c.alertness(r); r["n"] = len(r["valid"]); [r.pop(k, None) for k in ("cf2", "abs", "Yraw")]
        self.runs = runs; self.id = {r["run"]: i for i, r in enumerate(runs)}; self.splits = {k: v for k, v in c.splits_of(s["set"], runs, "tv").items() if (Path(s["d1"]) / f"{k}.npz").exists()}
        if name == "dev": self.splits = {k: v for k, v in self.splits.items() if runs[v[1][0]]["sub"] not in c.HELD}
        self.VR = [c.vols(r) for r in runs]; self.HR = [h.rows(r) for r in runs]; self.Bl = c.lag_basis(); self.T = {}; self.W = {}; self.pop = {}; self.pick = {}; err = []
        ko = {"ens": "other", "nostate": "other0"}[s["key"]]
        for sp, (tr, te) in self.splits.items():
            z0, z1 = np.load(Path(s["d0"]) / f"{sp}.npz"), np.load(Path(s["d1"]) / f"{sp}.npz"); use = tr + te; pick = json.loads(str(z1["picked" if s["key"] == "ens" else "picked_nostate"])); p0 = json.loads(str(z0["picked" if s["key"] == "ens" else "picked_nostate"])); self.pick[sp] = (p0, pick)
            HM = h.maps(dict(enumerate(self.HR)), use, tr, self.VR); far = {i: next(k for k in use[use.index(i) + 1:] + use if runs[k]["sub"] != runs[i]["sub"]) for i in te}
            HO = h.maps({**dict(enumerate(self.HR)), **{i: np.resize(self.HR[far[i]], (len(self.HR[i]), 4)) for i in te}}, use, tr, self.VR); self.pop[sp] = np.mean([self.HR[i][:, :2].var(0) for i in tr], 0)
            q = np.sqrt(pick["h"]); K = s["key"]; e1 = {i: z1[f"{K}|{runs[i]['run']}"].astype(float) for i in te}; o1 = {i: z1[f"{ko}|{runs[i]['run']}"].astype(float) for i in te}; e0 = {i: z0[f"{K}|{runs[i]['run']}"].astype(float) for i in te}
            A = np.concatenate([HM[i] - HO[i] for i in te]); B = np.concatenate([e1[i] - o1[i] for i in te]); W = np.linalg.lstsq(A, B, rcond=None)[0]; err.append(float(np.abs(A @ W - B).max())); self.W[sp] = W
            for i in te: self.T[i] = dict(split=sp, y=runs[i]["Ynb"][c.FIRST:].astype(float), e0=e0[i], e1=e1[i], o1=o1[i], H=HM[i], E=e1[i] - HM[i] @ W, sub=runs[i]["sub"], run=runs[i]["run"], far=runs[far[i]]["run"], W=sp)
        self.err = max(err)
    def rowsof(self, r, t, dead=None, avail=None):
        """heart.rows for a given list of beats. avail: moment at which every beat was known (seconds); a beat counts when both R + dead and avail lie before the end of the bin"""
        import numpy as np
        dead = self.h.DEAD if dead is None else dead; n = r["n"]; t = np.asarray(t, float); rr = np.diff(t); ok = (rr > .4) & (rr < 1.8); T = t[1:] + dead; T = T if avail is None else np.maximum(T, np.maximum(np.asarray(avail, float)[1:], np.asarray(avail, float)[:-1])); T, rr = T[ok], rr[ok]; x = np.full((n, 4), np.nan)
        for k in range(n):
            b = (k + 1) * .8; q = (T > b - 12) & (T <= b)
            if q.sum() >= 4: x[k] = 60 / rr[q][-4:].mean(), np.log(rr[q].std() + .005), 0, 0
        g = np.isfinite(x[:, 0]); assert g.any(), r["run"]; return x[np.maximum.accumulate(np.where(g, np.arange(n), np.argmax(g)))]
    def mapof(self, i, hr, sp=None):
        import numpy as np
        return self.c.lagged(self.h.causal(hr[:, :2], self.pop[sp or self.T[i]["split"]]), np.ones(2), self.VR[i][1], self.Bl)
    def pred(self, i, H): return self.T[i]["E"] + H @ self.W[self.T[i]["split"]]
    def people(self, f):
        """mean over scans inside a person, then the vector over people (sorted)"""
        import numpy as np
        o = {}
        for i, t in self.T.items():
            v = f(i, t)
            if v is not None and np.all(np.isfinite(v)): o.setdefault(t["sub"], []).append(v)
        self.who = sorted(o); return np.array([np.mean(o[u], 0) for u in self.who])
