"""Small result files for the figures, from the predictions on the machines.
    python export.py fill SET DIR[,FMRI_ONLY_DIR] OUT.json [all|held|dev]     r per person for every task, amount and arm of model/fill.py (first number: the arm, second: the best fill without EEG, third: population model)
    python export.py course SET DIR,FMRI_ONLY_DIR AMOUNT OUT.json             one scan with every second stretch hidden: the scan whose r is the median of all scans (chosen by this rule, not by eye)
ARM (default full) names the arm of the model: fin is the final personal step."""
import json, os, sys; os.environ.setdefault("REF", "joint"); sys.path[:0] = [os.environ.get("MODEL", "/data/code/model14")]
import score_fill as S
from score_fill import *
def clean(v): return None if isinstance(v, float) and v != v else float(v) if isinstance(v, (float, np.floating)) else v
if __name__ == "__main__":
    kind, set_, dirs = sys.argv[1:4]
    if kind == "fill":
        rows, M = rows_of(set_, dirs, sys.argv[5] if len(sys.argv) > 5 else "all"); json.dump([{k: ({u: [round(x, 5) for x in w] for u, w in v.items()} if k == "each" else clean(v)) for k, v in r.items()} for r in rows], open(sys.argv[4], "w")); print(len(rows), "rows,", {(r["task"], r["people"]) for r in rows})
    else:
        a = int(sys.argv[4]); P = load(dirs); runs = {r["run"]: r for r in runs_of(set_, ["cf2"])}; full, joint = [next(v for k, v in P.items() if k[0] == "gap" and k[1] == a and k[2] == m) for m in (os.environ.get("ARM", "full"), "joint")]
        r = {n: np.mean([corr(v[0][q], runs[n]["Ynb"][FIRST:][q].astype(float)).mean() for q in [(np.arange(len(v[0])) // a) % 2 == b for b in (0, 1)]]) for n, v in full.items()}; o = sorted(r, key=r.get); n = o[len(o) // 2]; y = runs[n]["Ynb"][FIRST:].astype(float); s, m = y.std(0), y.mean(0)
        json.dump(dict(set=set_, run=n, tr=runs[n]["tr"], amount=a, r=round(float(r[n]), 4), scans=len(o), real=((y - m) / s).round(4).tolist(), cable=((full[n][0] - m) / s).round(4).tolist(), without=((joint[n][0] - m) / s).round(4).tolist()), open(sys.argv[5], "w")); print(n, r[n])
