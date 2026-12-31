"""Breathing belt of the public data set (BIOPAC, own scanner trigger, so it runs on the scanner's clock and not on the EEG's).
 1  courses per volume: rv = spread of the belt signal in 6.3 s around the volume, rr = breaths a minute, lvl = mean level   -> /data/rev/breath.npz
 2  a clock test that needs no fMRI signal: breathing also changes the height of the R wave in the ECG, which runs on the EEG's clock. Lag between the two = error of time zero.
python -I belt.py PROCS   (reads downloaded text files only)"""
import numpy as np, json, gzip, sys, os, re, glob
from multiprocessing import Pool
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks
U = json.load(open("/data/code2/jne/twoday/runs_used.json"))["runs"]; ROOT = "/data/rev/resp/raw_data"
def path(r, what): p, t = r.split("-scan"); s, t = t.split("-", 1); m = re.match(r"(.+)-(\d+)$", t); t = f"{m[1]}_run-{int(m[2]):02d}" if m else t; b = f"sub-{p[3:]}/ses-{int(s):02d}/func/sub-{p[3:]}_ses-{int(s):02d}_task-{t}_recording-{what}_physio"; return f"{ROOT}/{b}"
def table(p):
    with gzip.open(p, "rt") as f: L = [l.split("\t") for l in f if l.strip()]
    o = []
    for l in L:
        try: o.append([float(x) if x.strip() not in ("n/a", "") else np.nan for x in l[:2]])
        except ValueError: pass
    return np.array(o, float).reshape(-1, 2)
def one(r):
    p = path(r, "respiratory"); q = path(r, "trigger"); o = dict(run=r)
    if not os.path.exists(p + ".tsv.gz"): return r, dict(o, state="no file"), None
    x = table(p + ".tsv.gz"); J = json.load(open(p + ".json")); f = np.load(f"/data/nat/fmri/{r}.npz"); e = np.load(f"/data/nat/eeg/{r}.npz"); V = len(f["fd"]); o.update(fs=J.get("SamplingFrequency"), start=J.get("StartTime"), secs=float(x[-1, 0] - x[0, 0]) if len(x) else 0, need=V * 2.1, state="ok")
    if len(x) < 100: return r, dict(o, state="empty"), None
    if os.path.exists(q + ".tsv.gz"): t = table(q + ".tsv.gz")[:, 0]; t = t[np.r_[True, np.diff(t) > 1.]]; o.update(trig=len(t), first=float(t[0]) if len(t) else None, step=float(np.median(np.diff(t))) if len(t) > 1 else None, last=float(t[-1]) if len(t) else None)
    g = np.arange(0, V * 2.1, .1); b = np.interp(g, x[:, 0] - (o.get("first") or 0.), x[:, 1]); far = g > x[-1, 0] + .2; o["missing"] = float(far.mean()); o["flat"] = float((np.abs(np.diff(b)) < 1e-6).mean()); top = np.percentile(b, 99.9); o["clipped"] = float((b >= b.max() - 1e-6).mean())
    lo = sosfiltfilt(butter(2, [.05, 1.], "band", fs=10, output="sos"), b); mid = (np.arange(V) * 2.1 + 1.05); win = lambda k: slice(max(0, int((mid[k] - 3.15) * 10)), int((mid[k] + 3.15) * 10)); rv = np.array([lo[win(k)].std() for k in range(V)]); pk, _ = find_peaks(lo, distance=15, prominence=.3 * lo.std()); o["breaths"] = float(60 * len(pk) / (V * 2.1)); rr = np.interp(mid, (g[pk][1:] + g[pk][:-1]) / 2, 60 / np.diff(g[pk])) if len(pk) > 3 else np.zeros(V); lvl = np.array([b[win(k)].mean() for k in range(V)])
    k = e["rpeaks"]; c = e["ecg"].astype(float); i = np.round(k * 250).astype(int); ok = (i > 15) & (i < len(c) - 15); i, k = i[ok], k[ok]; a = np.array([c[j - 12:j + 13].max() - np.median(c[j - 12:j + 13]) for j in i]); m = np.median(a); a = np.clip(a, m - 5 * np.median(np.abs(a - m)), m + 5 * np.median(np.abs(a - m))); d = np.interp(g, k, a); bp = butter(2, [.12, .5], "band", fs=10, output="sos"); u, v = sosfiltfilt(bp, d), sosfiltfilt(bp, b); u, v = u / u.std(), v / v.std(); n = len(u); L = np.arange(-150, 151); cc = np.array([np.mean(u[max(0, l):n + min(0, l)] * v[max(0, -l):n - max(0, l)]) for l in L]); env = np.abs(hilbert(cc)); env = env[30:-30]; L2 = L[30:-30] * .1; j = int(np.argmax(env)); o.update(lag=float(L2[j]), peak=float(env[j]), at0=float(env[120]), cc=[round(float(z), 3) for z in np.interp(np.arange(-12, 12.1, 1.), L2, env)])
    return r, o, dict(rv=rv, rr=rr, lvl=lvl)
if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as p: R = list(p.imap_unordered(one, U, chunksize=2))
    O = {r: o for r, o, _ in R}; json.dump(O, open("/data/rev/out/belt.json", "w")); good = [r for r, o, c in R if c is not None]; print(len(good), "of", len(U), "used runs have a belt file;", {r: O[r]["state"] for r in O if O[r]["state"] != "ok"})
    np.savez("/data/rev/breath.npz", **{f"{k}|{r}": v for r, o, c in R if c is not None for k, v in c.items()})
    q = lambda k, L=good: np.round(np.nanpercentile([O[r][k] if O[r].get(k) is not None else np.nan for r in L], [0, 5, 50, 95, 100]), 3).tolist(); [print(k, "min, 5%, median, 95%, max:", q(k)) for k in ("fs", "start", "first", "step", "missing", "flat", "clipped", "breaths", "peak", "lag")]
    print("triggers in the belt file minus volumes:", {d: n for d, n in zip(*np.unique([O[r].get("trig", -999) - round(O[r]["need"] / 2.1) for r in good], return_counts=True))})
    G = [r for r in good if json.load(open(f"/data/nat/eeg/log/{r}.json"))["from_"] == "gradients"]
    for name, S in (("all", good), ("grid from triggers", [r for r in good if r not in G]), ("grid from gradients", G)):
        st = [r for r in S if O[r]["peak"] > .25]; l = np.array([O[r]["lag"] for r in st]); print(f"{name}: {len(S)} runs, clear peak in {len(st)}; lag of the R wave behind the belt: median {np.median(l):+.2f} s, within 1.05 s of it {np.mean(np.abs(l - np.median(l)) < 1.05):.3f}; mean envelope by shift -12..12 s: {np.round(np.mean([O[r]['cc'] for r in S], 0), 2).tolist()}"); print("    away:", [(r, round(O[r]["lag"], 1), round(O[r]["peak"], 2), round(O[r]["at0"], 2)) for r in st if abs(O[r]["lag"] - np.median(l)) >= 1.05][:14])
    print("gradient runs one by one:", {r: (round(O[r]["lag"], 1), round(O[r]["peak"], 2), round(O[r]["at0"], 2)) for r in sorted(G)})
