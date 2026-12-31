"""Part S, S11b: ds003768 (rest) with runs instead of people kept apart. Every one of the 25 people with two usable runs is tested on each run while the other run is in the training.
    python byrun.py folds OUT.json                                        the split: 10 folds of 5 runs from 5 people; validation = all runs of 4 people who are not tested in the fold; the rest is for training
    python byrun.py net SPLIT.json ...                                    nets.py on this split (all further arguments go to it)
    python byrun.py linear SPLIT.json OUTDIR PROCS                        CABLE's single linear model on it (arms.py, arm own, val to)
    python byrun.py score OUT.json SPLIT.json NAME=BYRUN:PEOPLE ...       r of the same 25 people under both splits; BYRUN and PEOPLE are folders, with the prefix nostate@ for the linear model"""
import json, os, sys; from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__)); person = lambda n: n.split("-scan")[0]
def make(path, out):
    d = json.loads(Path(path).read_text()); runs = d["runs"]; P = {}
    for n in runs: P.setdefault(person(n), []).append(n)
    two = sorted(u for u, v in P.items() if len(v) == 2); one = sorted(set(P) - set(two)); assert len(two) == 25; F = []
    for k in range(10):
        u = [two[(k * 5 + j) % 25] for j in range(5)]; te = [P[x][(k // 5 + j) % 2] for j, x in enumerate(u)]; rest = [x for x in two if x not in u]; va = [n for x in [rest[(k * 7 + 5 * j) % 20] for j in range(3)] + [one[k % len(one)]] for n in P[x]]      # 5 test runs, 7 validation runs, 45 training runs
        F.append(dict(name=f"c3_r{k:02d}", test=te, val=va))
    n = [x for f in F for x in f["test"]]; assert len(n) == len(set(n)) == 50; assert all(not set(f["test"]) & set(f["val"]) and not {person(x) for x in f["test"]} & {person(x) for x in f["val"]} and len(set(f["val"])) == 7 for f in F)
    Path(out).write_text(json.dumps(dict(runs=runs, folds=F))); print(len(F), "folds", [len(runs) - len(f["test"]) - len(f["val"]) for f in F], "training runs")
def splits(path):
    d = json.loads(Path(path).read_text()); return {f["name"]: dict(train=[r for r in d["runs"] if r not in f["test"] and r not in f["val"]], val=f["val"], test=f["test"]) for f in d["folds"]}
if os.environ.get("BYRUN"):                                               # also in the worker processes, which import this file first
    sys.path[:0] = [HERE, os.environ.get("MODEL", "/data/code/model30")]; import cablea as C, arms
    def of(set_, runs, val): nm = [r["run"] for r in runs]; return {k: ([nm.index(n) for n in v["train"]], [nm.index(n) for n in v["test"]]) for k, v in splits(os.environ["BYRUN"]).items()}
    C.splits_of = arms.SPLITS = of
if __name__ == "__main__":
    a = sys.argv
    if a[1] == "folds": make(os.environ.get("C3FOLDS", "/data/folds2/c3_folds.json"), a[2])
    elif a[1] == "net":
        sys.path.insert(0, os.environ.get("NETS", "/data/code")); sys.argv = a[:1] + a[3:]; import nets
        nets.read_splits = lambda path, pattern="*": {f"c3|{k}": v for k, v in splits(a[2]).items()}; nets.queue(nets.options(a[3:] + ["--split", a[2]]))
    elif a[1] == "linear":
        import multiprocessing as mp, time; assert os.environ.get("BYRUN") == a[2]; out, procs, val, set_ = a[3], int(a[4]), "to", "C3"; base = arms.RUNS(set_, ["cf2"]); S = list(splits(a[2])); Y = {r["run"]: C.zs(r["Ynb"][C.FIRST:].astype("float64")) for r in base}
        with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
            for x in pool.imap_unordered(arms.job, [("own", set_, val, S[i::procs], out) for i in range(procs)]): print(x, flush=True)
            for x in pool.imap_unordered(C.combine, [(set_, val, s, ["m01"], f"{out}/own", Y) for s in S]): print("picked", *x, flush=True)
        print("BYRUN_LINEAR_DONE")
    elif a[1] == "score":
        import numpy as np; sys.path[:0] = [os.environ.get("MODEL", "/data/code/model30")]; from versus import runs_of, corr, FIRST; from scipy.stats import t as tdist
        Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of("C3", ["cf2"])}; te = sorted({n for v in splits(a[3]).values() for n in v["test"]}); U = sorted({person(n) for n in te}); D = {}; ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        def table(p):
            key, p = p.split("@") if "@" in p else ("", p); P = {}
            for f in sorted(Path(p).glob("*.npz")):
                z = np.load(f, allow_pickle=True)
                for k in z.files:
                    if (k.startswith(key + "|") if key else True) and (n := k.split("|")[-1]) in te: P[n] = np.mean(corr(np.asarray(z[k], float), Y[n])[:7])
            assert sorted(P) == te, (p, len(P)); return np.array([np.mean([P[n] for n in te if person(n) == u]) for u in U])
        for m in a[4:]:
            n, p = m.split("=", 1); x, y = map(table, p.split(":")); d = x - y; D[n] = dict(byrun=x.round(5).tolist(), people=y.round(5).tolist()); print(f"{n:10s} runs apart {x.mean():.4f}   people apart {y.mean():.4f}   difference {d.mean():+.4f} [{d.mean() - ci(d):+.4f}, {d.mean() + ci(d):+.4f}]  {(d > 0).sum()}/{len(d)}")
        Path(a[2]).write_text(json.dumps(dict(people=U, r=D)))
