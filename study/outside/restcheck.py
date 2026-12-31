"""After the lock, negative control. The person's RESTING EEG (during fMRI, first 98 volumes, no flicker) goes into the fitted models in place of the flicker EEG and is scored on the same checkerboard fMRI.
The flicker blocks always come at the same times of a run. A model that had learned the timetable instead of the EEG would still score here.
    python restcheck.py export PROCS          weights of the arm chk as plain matrices (export.py does it for the arm rest)
    python restcheck.py run OUT.json PROCS
    python restcheck.py check OUT.json PROCS  positive control: the flicker EEG (outside and during fMRI) through the same code must give the stored predictions of the fitted models. Otherwise a zero with resting EEG would mean nothing."""
import json, os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "2")
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import chk_model, out_model as M, export as X, scoring as S
D = Path("/data/outside/run"); EX = dict(rest=D / "export", chk=D / "export_chk"); NB = 257
class Rest(dict):
    def __missing__(self, k):
        with np.load(self["file"]) as z: return z["v26_" + ("cf2" if k == "abs" else k)][:NB]
def rests():
    out = []
    for n in sorted(M.used()):
        if "-rest" in n: f = M.NAT / f"{n}.npz"; z = np.load(f); out.append(Rest(run=n, sub=n.split("-scan")[0], valid=z["valid"][:NB], Ynb=np.full((98, 7), np.nan, np.float32), tr=2.1, file=str(f)))
    return [r for r in out if S.truth_of("-".join(r["run"].split("-")[:2]) + "-out")]
def flick():
    out = []
    for r in M.test_recs():
        if r["v"] == "" and r["run"].rsplit("-", 1)[1] in ("out", "on"): q = Rest(r); q["valid"] = r["valid"]; out.append(q)
    return out
def ex(m): return X.job(("chk", str(D / "chk"), str(EX["chk"]), m))
def pred(a):
    m, what = a if isinstance(a, tuple) else (a, "rest"); o = {}; R = rests() if what == "rest" else flick(); FE = {r["run"]: M._featurize(r, M.MEM[m]).astype(np.float32) for r in R}
    for a in EX:
        E = {k: v for k, v in np.load(EX[a] / f"{m}.npz").items()}
        for r in R: o[a, r["run"]] = X.apply(E, (int(r["sub"][3:]) - 1) % 6, r, FE[r["run"]])
    return o
if __name__ == "__main__":
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(int(sys.argv[-1]), maxtasksperchild=1) as pool:
        if sys.argv[1] == "export":
            for x in pool.imap_unordered(ex, M.ALL): print(x, flush=True)
        elif sys.argv[1] == "check":
            L = pool.map(pred, [(m, "flicker") for m in M.ALL], chunksize=1); P = {k: np.mean([l[k] for l in L], 0) for k in L[0]}; o = {}
            for a in EX:
                Z = {}; [Z.update({str(r): z["P"][i] for i, r in enumerate(z["test"])}) for z in (np.load(f) for f in sorted((D / a).glob("N_f?.npz")))]; c = lambda x: (x - x.mean(0)) / x.std(0); q = {r: (P[a, r].astype(float), Z[r].astype(float)) for k, r in P if k == a}; o[a] = dict(recordings=len(q), smallest_r=round(float(min(S.corr(x, y).min() for x, y in q.values())), 7), largest_difference_in_SD=float(max(np.abs(c(x) - c(y)).max() for x, y in q.values()))); print(a, "flicker EEG through the same code against the stored predictions:", o[a])
            json.dump(o, open(sys.argv[2], "w"), indent=1)
        else:
            R = rests(); print("bins per resting recording", sorted({len(r["valid"]) for r in R}), "| volumes", sorted({len(M.vols(r)[0]) for r in R}), "| flicker recordings", sorted({len(r["valid"]) for r in flick()}), sorted({len(M.vols(r)[0]) for r in flick()}), "| people", len({r["sub"] for r in R}), "runs", len(R)); L = pool.map(pred, M.ALL, chunksize=1); P = {k: np.mean([l[k] for l in L], 0) for k in L[0]}; names = S.truth(S.CHK[0])[1]; ix = [names.index(n) for n in ("Occipital pole", "Inferior occipital gyrus", "Calcarine cortex posterior", "Descending occipital gyrus")]; cu = S.seven(names)[0]; o = {}; f = lambda q: f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] p {q['p']:.4f} above {q['above']}/{q['n']}"
            for a in EX:
                s = S.by_person({(r, n): (lambda c: np.r_[c[cu], c[ix].mean()])(S.corr(P[a, r], S.truth(n)[0])) for q, r in P if q == a for n in S.truth_of("-".join(r.split("-")[:2]) + "-out")}); st = S.by_person({(r, "x"): S.corr(P[a, r][:, ix], np.repeat(S.stim(S.person(r))[:, None], 4, 1)).mean() for q, r in P if q == a})
                o[a] = {"cuneus": S.group([v[0] for v in s.values()]), "four regions": S.group([v[1] for v in s.values()]), "four regions, prediction with the stimulus course": S.group(list(st.values()))}; Z = {}; [Z.update({str(r): z["P"][i] for i, r in enumerate(z["test"])}) for z in (np.load(x) for x in sorted((D / a).glob("N_f?.npz")))]; w = S.by_person({(r, n): (lambda c: np.r_[c[cu], c[ix].mean()])(S.corr(Z[r].astype(float), S.truth(n)[0])) for r in Z if S.kind(r) == "out" and not S.version(r) for n in S.truth_of(r)}); both = sorted(set(w) & set(s))
                for j, nm in enumerate(("cuneus", "four regions")): o[a][f"{nm}, flicker EEG recorded outside, the same people"] = S.group([w[p][j] for p in both]); o[a][f"{nm}, flicker EEG recorded outside minus resting EEG"] = S.group([w[p][j] - s[p][j] for p in both])
                [print(a, "resting EEG |", n, f(q)) for n, q in o[a].items()]
            json.dump(o, open(sys.argv[2], "w"), indent=1)
    print("DONE restcheck", sys.argv[1])
