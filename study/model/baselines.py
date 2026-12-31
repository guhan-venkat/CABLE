"""Baselines that use one kind of signal each, for unseen people, on the same runs, splits, volumes and targets as cablea.py.

    python baselines.py SET OUT PROCS [splits|all] [to|tv]            writes OUT/KIND/{split}.npz (run -> volumes 12 to the end x signals)

  loudness   mean log power over all 26 channels and 22 bands: one number per 0.8 s
  drowsy     posterior alpha and theta log power, each with its own weights: two numbers
  index      the alertness index of CABLE alone: one number
  body       signals that are not scalp EEG. NeuroBOLT: heart (4), eye and muscle electrodes (20). Other sets: heart rate and its spread over 12 s from the ECG, head movement of every volume (FD) and its log
  heart, move, eyemuscle      parts of it, where they exist
Ridge on 30 lags (0.8 to 24 s before the volume; for body also up to 4 s after it), penalty per signal and scaling (absolute, or running z-score of the scan's own past) picked in 4 inner folds of training people by r.
Env EEG2 / FMRI2: folders with the cleaned EEG (R peaks) and the fMRI files (FD) for sets other than NeuroBOLT."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from cablea import *
GRID = np.logspace(-2, 8, 31); EEG2 = Path(os.environ.get("EEG2", "/data/eeg2")); FMRI2 = Path(os.environ.get("FMRI2", "/data/fmri2")); FOLD = dict(rest="rest", sleep="sleep", odd="oddball")
def ff(x):
    """gaps filled with the last valid value, column by column; a column without any valid value stays missing"""
    x = np.array(x, np.float64)
    for c in x.T:
        ok = np.isfinite(c)
        if ok.any(): c[:] = c[np.maximum.accumulate(np.where(ok, np.arange(len(c)), np.argmax(ok)))]
    return x
def raw_name(r): n = r["run"].split(":")[-1].replace("sleep_", ""); s, k = n.split("-scan"); return f"{s}-scan{int(k):02d}" if r["set"] == "odd" else f"sub-{s[3:]}{'_run-' if r['set'] == 'ucl' else '-run'}{int(k)}"
def body(r):
    """rows of 0.8 s x body signals, and the columns of every part"""
    n = len(r["valid"]); t = (np.arange(n) + 1) * .8
    if r["set"] == "nb":
        z = np.load(EV / f"phys/{r['run']}.npz"); a, b = z["ecg"].reshape(len(z["ecg"]), -1), z["eogemg"].reshape(len(z["eogemg"]), -1); x = np.full((n, a.shape[1] + b.shape[1]), np.nan); m = min(n, len(a)); x[:m] = np.c_[a, b][:m]; return ff(x), dict(heart=range(a.shape[1]), eyemuscle=range(a.shape[1], x.shape[1]))
    if r["set"] == "ucl": e, f = Path(EV / "ucl/eeg") / f"{raw_name(r)}.npz", Path(EV / "ucl/fmri") / f"{raw_name(r)}.npz"
    else: d = FOLD[r["set"]]; q = raw_name(r); e, f = EEG2 / d / (f"{q}.npz" if r["set"] == "odd" else f"{q.replace('-run', '_run-')}.npz"), FMRI2 / d / f"{q}.npz"
    z = np.load(e, allow_pickle=True); sf = float(z["sfreq"]); p = np.sort(z["rpeaks"]).astype(float) - float(np.asarray(z["trig"])[0]); p = p if np.median(np.diff(p)) < 10 else p / sf      # beats and triggers are in seconds in the repaired files, in samples in the older ones
    rr = np.diff(p); ok = (rr > .4) & (rr < 1.8); assert ok.mean() > .5, (r["run"], "no plausible heartbeats", float(ok.mean())); pt, rr = p[1:][ok], rr[ok]; hr, sd = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n):
        q = (pt > t[k] - 12) & (pt <= t[k])
        if q.sum() >= 4: hr[k], sd[k] = 60 / rr[q][-4:].mean(), rr[q].std()
    fd = np.load(f, allow_pickle=True)["fd"]; v = np.clip((np.arange(n) * .8 / r["tr"]).astype(int), 0, len(fd) - 1); return ff(np.c_[hr, sd, fd[v], np.log(fd[v] + .02)]), dict(heart=range(2), move=range(2, 4))
def courses(r, kind):
    P = ff(r["abs"].astype(np.float64)).reshape(len(r["valid"]), 26, 22)
    if kind == "loudness": return P.mean((1, 2))[:, None]
    if kind == "drowsy": return np.c_[P[:, POST, 4:6].mean((1, 2)), P[:, POST, 1:3].mean((1, 2))]
    if kind == "index": return alertness(r)[:, None]
    x, parts = body(r); return x if kind == "body" else x[:, list(parts[kind])]
def runz(x, h=60):
    """running z-score: mean and SD of the scan's own past (at least 60 rows)"""
    n = np.arange(1, len(x) + 1)[:, None]; m = np.cumsum(x, 0) / n; s = np.sqrt(np.maximum(np.cumsum(x ** 2, 0) / n - m ** 2, 0)); m[:h], s[:h] = m[h - 1], s[h - 1]; return (x - m) / (s + 1e-6)
def lagged(x, r, ahead=0): v, row = vols(r); return np.concatenate([x[np.clip(row - l, 0, len(x) - 1)] for l in range(1 - ahead, 31)], 1)
def path(X, Y, lams): w, V = np.linalg.eigh(X.T @ X); w = np.maximum(w, 0); C = V.T @ (X.T @ Y); return np.stack([V @ (C / (w + l)[:, None]) for l in lams])
def one(a):
    set_, val, sp, kind, out = a; runs = runs_of(set_, ["cf2"]); tr, te = splits_of(set_, runs, val)[sp]; f = Path(out) / kind / f"{sp}.npz"
    if f.exists(): return kind, sp, "there"
    C = {i: courses(runs[i], kind) for i in tr + te}; ah = int(os.environ.get("BODY_AHEAD", "5")) if kind in ("body", "heart", "move", "eyemuscle") else 0; Y = {i: zs(runs[i]["Ynb"][FIRST:].astype(np.float64)) for i in tr}; subs = sorted({runs[i]["sub"] for i in tr}); fold = {u: k % 4 for k, u in enumerate(subs)}; best = None
    for sc in ("abs", "runz"):
        X = {i: lagged(C[i] if sc == "abs" else runz(C[i]), runs[i], ah) for i in tr + te}; R = np.zeros((4, len(GRID), Y[tr[0]].shape[1]))
        def fit(ids): A = np.concatenate([X[i] for i in ids]); m, s = np.nan_to_num(np.nanmean(A, 0)), np.nan_to_num(np.nanstd(A, 0)) + 1e-9; return m, s, path(np.nan_to_num((A - m) / s), np.concatenate([Y[i] for i in ids]), GRID)      # a signal missing in a scan counts as average
        for k in range(4):
            a_, b_ = [i for i in tr if fold[runs[i]["sub"]] != k], [i for i in tr if fold[runs[i]["sub"]] == k]
            if not b_: continue
            m, s, W = fit(a_); R[k] = np.mean([[corr(q, Y[i]) for q in np.nan_to_num((X[i] - m) / s) @ W] for i in b_], 0)
        R = np.nan_to_num(R.mean(0)); j = R.argmax(0); sc_ = R.max(0).mean()
        if best is None or sc_ > best[0]: m, s, W = fit(tr); best = sc_, sc, {runs[i]["run"]: np.stack([np.nan_to_num((X[i] - m) / s) @ W[j[q], :, q] for q in range(R.shape[1])], 1) for i in te}
    f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, **best[2]); return kind, sp, best[1], round(best[0], 4)
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); val = sys.argv[5] if len(sys.argv) > 5 else "tv"; runs = runs_of(set_, ["cf2"]); S_ = list(splits_of(set_, runs, val)); S_ = S_ if len(sys.argv) < 5 or sys.argv[4] == "all" else sys.argv[4].split(",")
    kinds = os.environ.get("KINDS", "loudness,drowsy,index,body,heart," + ("eyemuscle" if runs[0]["set"] == "nb" else "move")).split(",")
    with mp.get_context("spawn").Pool(procs) as pool:
        for x in pool.imap_unordered(one, [(set_, val, s, k, out) for k in kinds for s in S_]): print(*x, flush=True)
