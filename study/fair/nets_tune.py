"""Tuning of SPaRCNet and SIREN on the 17 development people. The five untouched people and the other data sets are never loaded.

Six folds. Every development person is tested once; four others stop the training; the remaining 10 or 11 people train.
A run keeps the predictions for all unseen people after every epoch, for the weights as they are ("now") and for their running average
("ema"). Stopping rules are then compared without training again. Each run is also read in both directions: stop on the four and score the
three, stop on the three and score the four. Neither group took part in the training, so a run gives about seven honest scores.

  python nets_tune.py run sparcnet PLAN.jsonl OUT       PLAN: one setting per line, {"lr": .001, "folds": [0, 1, 2], "seeds": [42]}; what a line does not name is as in nets.SETTINGS; finished runs are skipped
  python nets_tune.py table sparcnet OUT [PATIENCE [REFERENCE]]      scores of every setting"""
import glob, json, os, sys, time
from nets import *

DEV = [f"sub{i:02d}" for i in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 15, 17, 19, 20, 22)]
FOLDS = [((0, 1, 2), (3, 4, 5, 6)), ((7, 8, 9), (10, 11, 12, 13)), ((14, 15, 16), (0, 1, 2, 3)), ((3, 4, 5), (6, 7, 8, 9)), ((10, 11, 12), (13, 14, 15, 16)), ((6, 13), (4, 9, 11, 15))]      # test, validation
KEYS = ("lr", "wd", "drop", "batch", "scale", "sched", "rate", "rw", "input", "epochs")


def dev_scans(arr="/data/arr"): return [f[:-4] for f in sorted(os.listdir(f"{arr}/nb")) if f.endswith(".npz") and person(f[:-4]) in DEV]
def dev_fold(k, scans):
    te, va = ([DEV[i] for i in q] for q in FOLDS[k]); return dict(train=[n for n in scans if person(n) not in te + va], val=[n for n in scans if person(n) in va], test=[n for n in scans if person(n) in te])
def label(s): return "_".join(f"{k}{s[k]:g}" if isinstance(s[k], (int, float)) else str(s[k]) for k in KEYS) + ("" if s.get("win", 3200) == 3200 else f"_win{s['win']}")


def run(net, plan, out):
    jobs = []
    for line in open(plan):
        if not line.strip() or line[0] == "#": continue
        q = json.loads(line); a = options(["--net", net] + [str(v) for k, x in q.items() if k not in ("folds", "seeds") for v in ("--" + k, x)]); s = vars(a); jobs += [(a, f, r, f"{out}/{net}/{label(s)}__f{f}_s{r}.npz") for r in q["seeds"] for f in q["folds"]]
    jobs = [j for j in jobs if not os.path.exists(j[3])]; os.makedirs(f"{out}/{net}", exist_ok=True); print(len(jobs), "runs", flush=True)
    data, T, shape = {}, {}, None
    for n, (a, f, seed, path) in enumerate(jobs):
        t = time.time(); dk = (a.scale, a.rate, a.input, a.win); mk = (a.batch, a.drop, a.rate, a.rw, a.input, a.win)
        if dk not in data: data.clear(); torch.cuda.empty_cache(); data[dk] = Data("nb", dev_scans(a.arr), a)
        D = data[dk]; assert all(person(x) in DEV for x in D.names); D.a = a; sp = dev_fold(f, D.names); D.prepare(sp)
        if mk not in T: T.clear(); torch.cuda.empty_cache(); T[mk] = Trainer(a, D.ch, D.len)
        idx = np.r_[D.part["val"], D.part["test"]]; nv = len(D.part["val"]); P = []
        def each(ep, now, avg):
            p = [predict(m, D, idx) for m in (now, avg)]; P.append(np.stack(p).astype(np.float16)); return [mean(score(q[:nv], D, D.part["val"])) for q in p]
        T[mk].ready or T[mk].warm(D, a)
        with gpu(): _, best, hist, sec = T[mk].fit(D, a, seed, each=each)
        P = np.stack(P, 1)
        np.savez(path + ".tmp.npz", P=P, scan=np.array(D.names)[D.scan[idx]], vol=D.vol[idx], y=D.Y[idx].astype(np.float32), nv=nv, loss=[h[0] for h in hist], seconds=sec, setting=json.dumps({k: vars(a)[k] for k in KEYS + ("win",)}), fold=f, seed=seed, train=len(D.part["train"])); os.replace(path + ".tmp.npz", path)
        print(f"{n + 1}/{len(jobs)} {os.path.basename(path)[:-4]} | {len(hist)} epochs, {sec:.0f} s, whole run {time.time() - t:.0f} s", flush=True)
    print("TUNE_DONE", net, flush=True)


def curves(z):
    """{person: variant x epoch mean r} and the people of the two unseen groups"""
    P, scan, vol, y, nv = z["P"].astype(np.float32), z["scan"], z["vol"], z["y"], int(z["nv"]); R = {}
    for n in dict.fromkeys(scan):
        w = (scan == n) & (vol >= FIRST); u, v = P[:, :, w], y[w]; u = u - u.mean(2, keepdims=True); v = v - v.mean(0)
        R.setdefault(person(n), []).append(((u * v).sum(2) / np.sqrt((u ** 2).sum(2) * (v ** 2).sum(0) + 1e-12)).mean(-1))
    return {k: np.mean(v, 0) for k, v in R.items()}, list(dict.fromkeys(map(person, scan[:nv]))), list(dict.fromkeys(map(person, scan[nv:])))


def stop(c, patience):
    """epoch kept by the stopping rule on a curve of mean r"""
    best = 0
    for e in range(len(c)):
        if c[e] > c[best]: best = e
        elif e - best >= patience: break
    return best


def read(net, out, patience=5):
    """one row per run, variant and unseen person: r at the epoch chosen on the other group"""
    rows = []
    for p in sorted(glob.glob(f"{out}/{net}/*.npz")):
        if p.endswith(".tmp.npz"): continue
        z = np.load(p); R, A, B = curves(z); s = json.loads(str(z["setting"]))
        for v, name in enumerate(("now", "ema")):
            for chosen_on, scored in ((A, B), (B, A)):
                e = stop(np.mean([R[q][v] for q in chosen_on], 0), patience)
                rows += [dict(s, label=label(s), fold=int(z["fold"]), seed=int(z["seed"]), variant=name, who=q, r=float(R[q][v][e]), epoch=e, test=scored is B, seconds=float(z["seconds"])) for q in scored]
    return rows


def table(net, out, patience=5, ref=None):
    """mean r on unseen people for every setting, and its paired difference from the reference setting (default: the one with most runs) on the same folds, seeds and people"""
    rows = read(net, out, int(patience)); tab = {}
    for q in rows: tab.setdefault((q["label"], q["variant"]), {})[q["fold"], q["seed"], q["who"]] = q
    ref = ref or max({l for l, _ in tab}, key=lambda l: len(tab[l, "now"]))
    print(f"{net}, patience {patience}. reference: {ref}\n    r   test people  runs epoch  difference from the reference (SE over people)")
    for (l, v), q in sorted(tab.items(), key=lambda t: -np.mean([x["r"] for x in t[1].values()])):
        both = [k for k in q if k in tab[ref, v]]; d = {}
        for k in both: d.setdefault(k[2], []).append(q[k]["r"] - tab[ref, v][k]["r"])
        d = [np.mean(x) for x in d.values()]; f = lambda c: np.mean([x[c] for x in q.values()])
        print(f"{f('r'):.4f}  {np.mean([x['r'] for x in q.values() if x['test']]):.4f}  {len({k[:2] for k in q}):4d}  {f('epoch'):4.1f}   " + (f"{np.mean(d):+.4f} ({np.std(d, ddof=1) / len(d) ** .5:.4f})" if len(d) > 1 else " " * 16) + f"  {v}  {l}")


if __name__ == "__main__":
    if sys.argv[1] == "run": run(*sys.argv[2:5])
    else: table(*sys.argv[2:])
