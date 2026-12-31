"""Scores of nat_model.py cal.   python score_twoday.py DIR OUT.json      (every arm of PROTOCOL_twoday.md; nothing is chosen here)
r per run and signal over volumes 12 on, mean of the seven signals, runs averaged inside a person, then people. Differences are paired inside a person on the same runs.
p: two-sided exact sign flip over people. Intervals: 95% t intervals over people."""
import csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import numpy as np
from scipy.stats import t as tdist, spearmanr
import runs as N
FIRST = 12; SIG = ["cuneus", "Heschl", "middle frontal", "precuneus", "putamen", "thalamus", "global signal"]
zs = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-9); corr = lambda a, b: (zs(a) * zs(b)).mean(0)
def flip(d):
    d = np.asarray(d, float); n = len(d); S = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1 if n <= 20 else np.random.default_rng(0).choice([-1, 1], (100000, n)); return float(np.mean(np.abs(S @ d) >= abs(d.sum()) - 1e-12))
def ci(d): d = np.asarray(d, float); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return [round(float(v), 4) for v in (d.mean(), d.mean() - h, d.mean() + h)]
def load(dir_, cache="/data/nat/cache3"):
    U = json.loads((HERE / "runs_used.json").read_text()); P = {}
    for f in sorted(Path(dir_).glob("nat*.npz")):
        z = np.load(f)
        for k in z.files: a, n = k.split("|"); P.setdefault(a, {})[n] = z[k].astype(float)
    return U, P, {n: np.load(f"{cache}/{n}.npz")["Ynb"][FIRST:].astype(float) for n in U["runs"]}
class Table:
    def __init__(s, U, P, Y): s.U, s.P, s.Y = U, P, Y; s.memo = {}
    def test_runs(s, q, day): return [n for n in s.U["runs"] if N.person(n) == q and N.session(n) == s.U["days"][q][day]]
    def r(s, arm, n):
        """seven correlations of one run"""
        if (arm, n) not in s.memo: s.memo[arm, n] = corr(s.P[arm][n], s.Y[n])
        return s.memo[arm, n]
    def person(s, arm, q, day, also=(), only=None):
        """mean over the runs that all named arms have"""
        L = [n for n in s.test_runs(q, day) if all(n in s.P[a] for a in (arm, *also)) and (only is None or only(n))]; return np.mean([s.r(arm, n) for n in L], 0) if L else None
    def compare(s, a, b, day, only=None, days=(1, 0)):
        """arm a minus arm b, paired on runs; day None: mean of both directions"""
        D = {}
        for q in sorted(s.U["days"]):
            v = [(s.person(a, q, d, (b,), only), s.person(b, q, d, (a,), only)) for d in ([day] if day is not None else days)]; v = [x for x in v if x[0] is not None]
            if v: D[q] = np.mean([np.array(x) for x in v], 0)
        d = np.array([D[q][0].mean() - D[q][1].mean() for q in D]); return dict(people=len(d), a=round(float(np.mean([D[q][0].mean() for q in D])), 4), b=round(float(np.mean([D[q][1].mean() for q in D])), 4), diff=ci(d), p=round(flip(d), 5), better=int((d > 0).sum()), signals=dict(zip(SIG, np.round(np.mean([D[q][0] - D[q][1] for q in D], 0), 4).tolist())), each={q: [round(float(D[q][0].mean()), 4), round(float(D[q][1].mean()), 4)] for q in D})
    def level(s, arm, day, only=None):
        D = {q: s.person(arm, q, day, (), only) for q in sorted(s.U["days"])}; D = {q: v.mean() for q, v in D.items() if v is not None}; v = np.array(list(D.values())); return dict(people=len(v), r=ci(v), p=round(flip(v), 5), above_zero=int((v > 0).sum()), each={q: round(float(x), 4) for q, x in D.items()})
PAIR = {"rest": "rest", "inscapes": "inscapes", "checker": "checker", "dmh": "dme", "dme": "dmh", "monkey2": "monkey1", "monkey5": "monkey1", "monkey1": "monkey2"}      # the run of the other day that stands for "the same task" (films: same length and place in the session)
def from_targets(T):
    """three predictions that use no EEG: the own course of the other day (time only), the mean course of all people outside the fold in the same run (stimulus only), and the wrong target"""
    U, P, Y = T.U, T.P, T.Y; people = sorted(U["days"]); fold = {q: k for k in range(6) for q in people[k::6]}; P["time"], P["stim"], P["wrong pop"], P["wrong day"] = {}, {}, {}, {}; W = {}
    for q in people:
        for d in (0, 1):
            other = {N.task(n): n for n in T.test_runs(q, 1 - d)}
            for n in T.test_runs(q, d):
                k = N.task(n); s = N.stim(n); j = other.get(k if s in ("rest", "inscapes", "checker") else PAIR.get(s, "-") + k[len(s):]); L = len(Y[n])
                if j and min(len(Y[j]), L) >= L - 5: x = np.zeros((L, 7)); m = min(len(Y[j]), L); x[:m] = zs(Y[j])[:m]; P["time"][n] = x
                O = [zs(Y[o])[:L] for o in U["runs"] if N.task(o) == k and N.person(o) != q and fold.get(N.person(o)) != fold[q] and len(Y[o]) >= L - 5]
                if len(O) > 2: P["stim"][n] = np.nanmean([np.r_[o, np.full((L - len(o), 7), np.nan)] for o in O], 0); P["stim"][n] = np.nan_to_num(P["stim"][n])
                S = [o for o in T.test_runs(q, d) if N.stim(o) != s and o in P["pop"]]
                for a in ("pop", "day"):
                    v = [corr(P[a][n][:min(L, len(Y[o]))], Y[o][:min(L, len(Y[o]))]).mean() for o in S] if n in P.get(a, {}) else []
                    if v: W.setdefault((a, d), {}).setdefault(q, []).append(np.mean(v))
    for a in ("wrong pop", "wrong day"): P.pop(a)
    return {f"{a}, day {d + 1}": dict(r=ci([np.mean(x) for x in v.values()]), p=round(flip([np.mean(x) for x in v.values()]), 4)) for (a, d), v in W.items()}
def without_motion_and_pulse(U, P, Y, base="/data/nat"):
    """the same tables after framewise displacement and pulse rate, each at 0, 2, 4, 6 and 8 volumes before, are regressed out of target and prediction, run by run"""
    Z = {}
    for n in U["runs"]:
        fd = np.load(f"{base}/fmri/{n}.npz")["fd"].astype(float); b = np.load(f"{base}/eeg/{n}.npz")["rpeaks"]; t = np.arange(len(fd)) * 2.1 + 1.05; hr = np.interp(t, (b[1:] + b[:-1]) / 2, 60 / np.diff(b)); lag = lambda x, k: np.r_[np.full(k, x[0]), x[:len(x) - k]]
        z = np.stack([lag(x, k) for x in (fd, hr) for k in (0, 2, 4, 6, 8)], 1)[FIRST:]; z = np.c_[np.ones(len(z)), zs(z)]; Z[n] = np.eye(len(z)) - z @ np.linalg.pinv(z); assert len(z) == len(Y[n])
    return Table(U, {a: {n: Z[n] @ v for n, v in q.items()} for a, q in P.items()}, {n: Z[n] @ y for n, y in Y.items()})
def personal_part(T, d):
    """is the personal part of the prediction the same on both days? r over volumes between what the other day adds to the population prediction and what the same day adds, mean of signals, runs, people; and the same for another person's day"""
    P, o = T.P, {}
    for arm in ("daym", "sham", "shift"):
        v = {}
        for q in sorted(T.U["days"]):
            r = [corr(P[arm][n] - P["pop"][n], P["same"][n] - P["pop"][n]).mean() for n in T.test_runs(q, d) if n in P.get(arm, {}) and n in P["same"]]
            if r: v[q] = float(np.mean(r))
        if v: o[arm] = dict(people=len(v), r=ci(list(v.values())), p=round(flip(list(v.values())), 5), each={q: round(x, 3) for q, x in v.items()})
    q = [k for k in o["daym"]["each"] if k in o.get("sham", {}).get("each", {})]
    if q: x = [o["daym"]["each"][k] - o["sham"]["each"][k] for k in q]; o["daym - sham"] = dict(people=len(q), r=ci(x), p=round(flip(x), 5))
    return o
def run(dir_, out):
    U, P, Y = load(dir_); T = Table(U, P, Y); wrong = from_targets(T); o = dict(people=len(U["days"]), days={q: U["days_between"][q] for q in U["days"]}, wrong_target=wrong); rest = lambda n: N.stim(n) == "rest"; film = lambda n: N.stim(n) not in ("rest", "inscapes", "checker"); have = lambda a: a in P
    for d, tag in ((1, "day 2 predicted from day 1"), (0, "day 1 predicted from day 2"), (None, "both directions")):
        b = o[tag] = dict(); C = [("day", "pop"), ("daylen", "pop"), ("sham", "pop"), ("own", "pop"), ("shift", "pop"), ("same", "pop"), ("daym", "pop"), ("same", "daym"), ("day", "sham"), ("day", "own"), ("time", "pop"), ("day", "time"), ("stim", "pop"), ("day5", "pop"), ("day10", "pop"), ("day20", "pop")]
        for x, y in C:
            if have(x) and have(y): b[f"{x} - {y}"] = T.compare(x, y, d)
        for name, f in (("rest", rest), ("inscapes", lambda n: N.stim(n) == "inscapes"), ("checker", lambda n: N.stim(n) == "checker"), ("films", film)):
            for x, y in (("day", "pop"), ("sham", "pop"), ("time", "pop"), ("same", "pop"), ("daym", "pop"), ("same", "daym"), ("stim", "pop")): b[f"{x} - {y} | {name}"] = T.compare(x, y, d, f)
        if have("rest"): b["rest - pop | rest"] = T.compare("rest", "pop", d, rest)
        if d is not None: b["agreement of the personal part with the same day"] = personal_part(T, d)
        if d is not None: b["levels"] = {a: T.level(a, d) for a in P}
        g = T.compare("day", "pop", d)["each"]; q = sorted(g); gain = np.array([g[k][0] - g[k][1] for k in q]); D = np.array([U["days_between"][k] for k in q], float); rho = spearmanr(D, gain)[0]; rng = np.random.default_rng(0); nul = [spearmanr(rng.permutation(D), gain)[0] for _ in range(10000)]; b["gain against days between"] = dict(rho=round(float(rho), 3), p=round(float((1 + np.sum(np.abs(nul) >= abs(rho) - 1e-12)) / 10001), 4), table=[[k, int(a), round(float(x), 4)] for a, k, x in sorted(zip(D, q, gain))])
        m = T.compare("same", "pop", d)["each"]; h = T.compare("daym", "pop", d)["each"]; u = np.array([m[k][0] - m[k][1] for k in m]), np.array([h[k][0] - h[k][1] for k in m]); B = rng.integers(0, len(u[0]), (20000, len(u[0]))); ra = u[1][B].mean(1) / u[0][B].mean(1); b["share of the same-day gain that the other day gives"] = [round(float(v), 3) for v in (u[1].mean() / u[0].mean(), *np.quantile(ra, [.025, .975]))]
    T2 = without_motion_and_pulse(U, P, Y); o["after motion and pulse are regressed out"] = {tag: {f"{x} - {y}": T2.compare(x, y, d) for x, y in (("day", "pop"), ("sham", "pop"), ("day", "sham"), ("same", "pop"), ("daym", "pop"))} for d, tag in ((1, "day 2 predicted from day 1"), (0, "day 1 predicted from day 2"), (None, "both directions"))}
    json.dump(o, open(out, "w"), indent=1); w = csv.writer(open(str(out).replace(".json", "_runs.csv"), "w")); arms = [a for a in P]; w.writerow(["run", "person", "test_day", "volumes", *arms])
    for q in sorted(U["days"]):
        for d in (0, 1):
            for n in T.test_runs(q, d): w.writerow([n, q, d + 1, len(Y[n]), *[round(float(T.r(a, n).mean()), 4) if n in P[a] else "" for a in arms]])
    return o
if __name__ == "__main__":
    o = run(sys.argv[1], sys.argv[2])
    for tag in ("day 2 predicted from day 1", "day 1 predicted from day 2", "both directions"):
        print("==", tag)
        for k, v in o[tag].items():
            if isinstance(v, dict) and "diff" in v: print(f"  {k:28s} people {v['people']:2d}  {v['a']:.4f} vs {v['b']:.4f}   {v['diff'][0]:+.4f} [{v['diff'][1]:+.4f}, {v['diff'][2]:+.4f}]  p {v['p']:.5f}  better {v['better']}")
            elif k.startswith("agreement"): [print(f"  {k}: {a}", w["r"], "p", w["p"]) for a, w in v.items()]
            elif k != "levels": print(" ", k, v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "table"})
    for tag, b in o["after motion and pulse are regressed out"].items(): print("== after motion and pulse are regressed out:", tag); [print(f"  {k:28s} people {v['people']:2d}  {v['a']:.4f} vs {v['b']:.4f}   {v['diff'][0]:+.4f} [{v['diff'][1]:+.4f}, {v['diff'][2]:+.4f}]  p {v['p']:.5f}  better {v['better']}") for k, v in b.items()]
    print("wrong target", o["wrong_target"])
