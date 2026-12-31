"""Part Q: the output waits for later EEG and heartbeats. Scores of four runs of cablea.py on the same people.
    python later.py SET KEY OUT.json past=DIR past_h=DIR later=DIR later_h=DIR        KEY ens, nostate (g = 0) or m01; _h = with the heart; SET with '~' for ':'
    python later.py pool FILE.json ...                                                Q1 and Q2 over the people of several files
r per scan and signal, mean of 7, scans averaged inside a person."""
import json, sys; import numpy as np
from scipy.stats import t as tdist
rng = np.random.default_rng(0)
def line(d, n=100000): d = np.asarray(d, float); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); s = np.concatenate([(rng.choice([-1., 1.], (5000, len(d))) * d).mean(1) for _ in range(n // 5000)]); return f"{d.mean():+.4f} [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}] {int((d > 0).sum())}/{len(d)} p {(1 + (np.abs(s) >= abs(d.mean()) - 1e-12).sum()) / (n + 1):.5f}"
def tests(P): a, b, c, d = [np.array([p[k] for p in P]) for k in ("past", "past_h", "later", "later_h")]; print("   EEG", round(a.mean(), 4), "->", round(c.mean(), 4), line(c - a)); print("   EEG and heart", round(b.mean(), 4), "->", round(d.mean(), 4), "Q1", line(d - b)); print("   gain of the heart", round((b - a).mean(), 4), "->", round((d - c).mean(), 4), "Q2", line((d - c) - (b - a)))
if sys.argv[1] == "pool":
    A = []
    for f in sys.argv[2:]: x = json.load(open(f)); print(f.split("/")[-1], len(x["people"]), "people"); tests(x["people"].values()); A += list(x["people"].values())
    if len(sys.argv) > 3: print("ALL", len(A), "people"); tests(A)
    raise SystemExit
sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__)), __import__("os").getcwd()]
from cablea import *
set_, key, out = sys.argv[1].replace("~", ":"), *sys.argv[2:4]; Y = {r["run"].split(":")[-1]: (r["sub"].split(":")[-1], r["Ynb"][FIRST:].astype(float)) for r in runs_of(set_, ["cf2"])}; S = {}; NM = json.load(open(os.environ["NAMES"])) if os.environ.get("NAMES") else {}      # NAMES: {name in the runs of part M: name of the file}, for NATVIEW
for a in sys.argv[4:]:
    k, d = a.split("="); seen = 0
    for f in sorted(Path(d).glob("*.npz")):
        z = np.load(f)
        for q in z.files:
            if q.startswith(key + "|"): n = q.split("|")[1].split(":")[-1]; n = NM.get(n, n); seen += 1; S.setdefault(Y[n][0], {}).setdefault(k, {}).setdefault(n, []).append(corr(z[q].astype(float), Y[n][1]).mean())
    print(k, seen, "scans", flush=True)
P = {s: {k: float(np.mean([np.mean(v) for v in x.values()])) for k, x in d.items()} for s, d in S.items()}; assert all(len(p) == 4 for p in P.values()); json.dump(dict(set=set_, key=key, people=P), open(out, "w")); tests(P.values())
