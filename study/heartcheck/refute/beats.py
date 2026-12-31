"""Beats of every test scan by four detectors, against the saved beats. Reads the ECG only.   python beats.py held|ucl|nat [PROCS]
writes OUT/beats_{set}.npz ({run}|name|t and |av, seconds after the first trigger) and prints one line per person"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/data/code/heartlib", "/data/code/eeg", "/data/code/eeg768_repo", "/data/code2/jne/twoday/frozen", "/data/code/jne/eeg"]
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "1"
import numpy as np, json; from pathlib import Path
import detect as d
O = Path("/data/out/heartcheck/refute")
def one(f):
    z = np.load(f); e, sf, t0, b, end = z["e"].astype(float), float(z["sf"]), float(z["t0"]), z["beats"], float(z["end"]); r = {"saved": (b, b + .2)}
    a, k = int(t0 * sf), min(len(e), int((t0 + end) * sf)); x = e[max(0, a - int(20 * sf)):k]; s = t0 - max(0, a - int(20 * sf)) / sf      # the online detectors start 20 s before the first trigger where the file has it, else at the trigger
    for n, fn in (("online_pt", d.online_pt), ("online_tm", d.online_tm)): t, av = fn(x, sf); r[n] = (t - s, av - s)
    r["two_ma"] = (d.two_ma(x, sf) - s, None)
    try:
        import clean768; p, c, _, _ = clean768.beats1(np.clip(x, *np.percentile(x, [.05, 99.95])), 0, len(x), 1., 30.); r["ecg_only"] = (np.asarray(p, float) / sf - s, None)
    except Exception as ex: r["err"] = repr(ex)[:200]
    q = {n: d.agree(b, r[n][0], 0, end) for n in ("online_pt", "online_tm", "two_ma", "ecg_only") if n in r}; rr = np.diff(b[(b > 0) & (b < end)]); q["plausible"] = float(((rr > .4) & (rr < 1.8)).mean()); q["hr"] = float(60 / np.median(rr)); q["jump"] = float((np.abs(np.diff(rr)) > .3 * np.median(rr)).mean()); return f.stem, r, q
if __name__ == "__main__":
    import multiprocessing as mp
    which, procs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2; F = sorted((O / "ecg" / which).glob("*.npz"))
    if which == "nat": keep = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nat_runs.txt")).read().split()); F = [f for f in F if f.stem in keep]
    S, Q = {}, {}
    with mp.get_context("spawn").Pool(procs) as pool:
        for n, r, q in pool.imap(one, F):
            if "err" in r: print(n, r.pop("err"))
            Q[n] = q; S.update({f"{n}|{k}|t": v[0] for k, v in r.items()}); S.update({f"{n}|{k}|av": v[1] for k, v in r.items() if v[1] is not None})
    np.savez(O / f"beats_{which}.npz", **S); json.dump(Q, open(O / f"beats_{which}.json", "w")); per = {}
    for n, q in Q.items(): per.setdefault(n.split("-scan")[0], []).append(q)
    print("person  scans  HR  jumps |", " | ".join(f"{k}: F1  r(rate)" for k in ("online_pt", "online_tm", "two_ma", "ecg_only")))
    for u, v in sorted(per.items()): print(f"{u}  {len(v)}  {np.mean([q['hr'] for q in v]):.0f}  {np.mean([q['jump'] for q in v]):.3f} |", " | ".join(f"{np.mean([q[k]['f1'] for q in v]):.3f} (min {np.min([q[k]['f1'] for q in v]):.3f}) {np.nanmean([q[k]['r'] for q in v]):.3f}" for k in ("online_pt", "online_tm", "two_ma", "ecg_only") if k in v[0]))
    for k in ("online_pt", "online_tm", "two_ma", "ecg_only"): x = [np.mean([q[k]["f1"] for q in v if k in q]) for v in per.values()]; print(k, "median F1 over people", round(float(np.median(x)), 4), "people above .98:", sum(i > .98 for i in x), "of", len(x), "| offset median", round(float(np.nanmedian([q[k]["off"] for q in Q.values() if k in q])), 3))
    print("BEATS_DONE")
