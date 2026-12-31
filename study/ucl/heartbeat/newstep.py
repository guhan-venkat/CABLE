"""UCL set, EEG only. Would the new heartbeat step of ../../eeg/clean768.py (31-beat average + tested components) do better here than the authors' step?
known, twin   EEG without artefact through the new step at the person's own marks, judged as in heart.py
sum           known EEG + the artefact that the authors took out of this person's signal (before minus export), so the truth is known. Each step
              gets the sum. The artefact is their 21-beat average, so it holds little change from beat to beat, which is what the components are for
left          the signal before the step, cleaned by each step: how much heartbeat is left, as in leftover.py
    python newstep.py PROCS CLEAN768_PY [IDS]      after run.sh; CLEAN768_PY is the file to test, its function heart(Y, R times, first, last) is used"""
import hashlib, importlib.util, json, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "2")
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
from scipy.signal import butter, sosfiltfilt
def one(a):
    i, path = a; import ucl, b9ext as s; from before import DIR; from heart import aas, obs, known, twin, judge, feature, DELAY, FS, N; from leftover import left
    sp = importlib.util.spec_from_file_location("clean768", path); c7 = importlib.util.module_from_spec(sp); sp.loader.exec_module(c7); new = lambda x, r, a, b: x - c7.heart(x, r, a, b)[0]
    g = np.random.default_rng(int(i)); n, X, v, r = ucl.export(i); a = v[0]; T = X.shape[1]; b = min(a + N, T); d = round(DELAY[i] * FS); names = list(ucl.VU26); out = dict(id=i)
    e = np.load(ucl.OUT / f"eeg/sub-{i}_run-1.npz"); x26 = s.vu26(e["eeg"].astype(float) * 1e6, [str(c) for c in e["channels"]], 250.); rin = r[(r >= a) & (r < b)] - a; L = x26.shape[1]; K = known(L, names, g); W = twin(x26, g); both = lambda x, y: dict(judge(x, y), feature=feature(x, y, names))
    out["known"], out["twin"] = both(K, new(K, rin, 0, L)), both(W, new(W, rin, 0, L)); lk = ucl.used(i); f = butter(4, [.5, 35], btype="band", fs=FS, output="sos"); B, E = (sosfiltfilt(f, q, axis=1) for q in (np.load(f"{DIR}/before/{i}.npz")["x"].astype(float)[lk][:, :T], X[lk]))
    H = c7.heart(B, r, a, b); out["components"] = int(H[1]); out["against the export"] = judge(E[:, a:b], (B - H[0])[:, a:b]); x = K + s.vu26((B - E)[:, a:b], [n[k] for k in lk], 250.); out["sum"] = {k: both(K, y) for k, y in (("no step", x), ("authors", aas(x, rin, d)[0]), ("obs", obs(x, rin)[0]), ("new", new(x, rin, 0, L)))}
    q = r[(r > a + 400) & (r < b - 400)] - a; m = int(np.median(np.diff(r))); g = np.random.default_rng(0); out["left"] = {k: left(x[:, a:b], q, m, g) for k, x in (("before", B), ("authors", E), ("obs", obs(B, r)[0]), ("new", B - H[0]))}; return json.dumps(out)
if __name__ == "__main__":
    import multiprocessing as mp, ucl; from before import DIR
    path = os.path.abspath(sys.argv[2]); ids = sys.argv[3].split(",") if len(sys.argv) > 3 else ucl.IDS; R = []; f = lambda v, lo=True: f"{np.median(v):.3f} ({np.min(v) if lo else np.max(v):.3f})"
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=1) as p, open(DIR + "/newstep.jsonl", "w") as fh:
        for l in p.imap(one, [(i, path) for i in ids]): R.append(json.loads(l)); fh.write(l + "\n")
    print("file tested: sha256", hashlib.sha256(open(path, "rb").read()).hexdigest()); print(len(R), "people, median (worst)   kept | error/true | r of signal | r of 2 s power course")
    for nm, get in [(k + ", new step", (lambda k: lambda d: d[k])(k)) for k in ("known", "twin")] + [("known + artefact, " + k, (lambda k: lambda d: d["sum"][k])(k)) for k in ("no step", "authors", "obs", "new")] + [("real signal, new step against the export", lambda d: d["against the export"])]:
        print(nm); [print(f"   {b:6s}", " | ".join(f([get(d)[b][j] for d in R], j != 1) for j in range(4))) for b in ("delta", "theta", "alpha")]
        if "feature" in get(R[0]): print("   model's feature", {k: f([get(d)["feature"][k] for d in R]) for k in ("theta", "alpha", "alertness")})
    print("components the new step uses:", {d["id"]: d["components"] for d in R}); print("heartbeat left: locked average uV, chance | theta by heart phase, chance | alpha, chance")
    for k in ("before", "authors", "obs", "new"): print(f"   {k:8s} median", np.median([d["left"][k] for d in R], 0).round(3).tolist(), "highest", np.max([d["left"][k] for d in R], 0).round(3).tolist(), {d["id"]: d["left"][k] for d in R if d["id"] in ("36", "43")})
