"""All maps once more straight from the EEG files, with two references: as recorded (FCz) and the average of the 26 channels.

    python reference.py C1a|C3 MAPS_DIR PRED_DIR [PROCS]          writes MAPS_DIR/ref_SET.json and ref_SET.npz

Why: with FCz as reference whatever happens at FCz enters every channel, so a map on the scalp may look flatter than the activity is. The first reference repeats maps.py from raw data
(windows cut at the triggers, no feature cache, no row rule) and has to give the same maps; the second one shows how much the maps depend on the reference.
Signals: the predictions of CABLE and the measured fMRI as scored, volumes 12 to the end. Window: 2 s, Hann, its middle D seconds before the middle of the volume. Power: mean over the bins of a 2 Hz band, log.
Windows with more than 500 uV in any channel are left out. Fisher z per scan, mean over scans, people as units."""
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); from check import CH, files, read
REFS = ["recorded", "average"]; D = np.arange(31) * .8 + 1.65; LOW = 1 + 2 * np.arange(22)
def one(a):
    set_, n, e, f, v, S = a; x, ch, sf, trig, _, _ = read(set_, e, f); low = [c.lower().rstrip("'") for c in ch]; x = x[[low.index(c.lower()) for c in CH]]; L = int(round(2 * sf)); w = np.hanning(L); fr = np.fft.rfftfreq(L, 1 / sf); sel = [np.nonzero((fr >= lo) & (fr < lo + 2))[0] for lo in LOW]; out = np.full((2, S.shape[1], 26, 22, len(D)), np.nan, np.float32); assert v.max() < len(trig), (n, v.max(), len(trig))
    for q, dl in enumerate(D):
        i0 = np.round((trig[v] + 1.05 - dl) * sf).astype(int) - L // 2; ok = (i0 >= 0) & (i0 + L <= x.shape[1]); s = x[:, i0[ok][:, None] + np.arange(L)]; good = np.abs(s - s.mean(2, keepdims=True)).max((0, 2)) <= 500; s = s[:, good]; y = S[ok][good]; y = y - y.mean(0); y = y / np.sqrt((y ** 2).sum(0))
        for r in range(2):
            u = s if r == 0 else s - s.mean(0); P = np.abs(np.fft.rfft((u - u.mean(2, keepdims=True)) * w, axis=2)) ** 2; p = np.log(np.stack([P[:, :, b].mean(2) for b in sel], 2) + 1e-12); p = p - p.mean(1, keepdims=True); p = p / np.sqrt((p ** 2).sum(1, keepdims=True)); out[r, :, :, :, q] = np.arctanh(np.einsum("vs,cvb->scb", y, p))
    return n, out
if __name__ == "__main__":
    import multiprocessing as mp, cablea, maps, stats
    set_, d, pd_ = sys.argv[1:4]; t0 = time.time(); runs = cablea.runs_of(set_, ["cf2"]); P = maps.predictions(pd_); where = {f[0]: f for f in files(set_)}; J = []
    for r in runs: v, _ = cablea.vols(r); n = r["run"]; J.append((set_, *where[n], v, np.c_[P["ens", n], cablea.zs(r["Ynb"][v].astype(np.float64))])); assert len(P["ens", n]) == len(v)
    people = sorted({r["sub"] for r in runs}); of = {r["run"]: r["sub"] for r in runs}; del runs; print(set_, len(J), "scans", len(people), "people", flush=True); got = {}
    with mp.get_context("spawn").Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 2) as pool:
        for n, o in pool.imap_unordered(one, J): got[n] = o; print(n, f"{time.time() - t0:.0f}s", flush=True)
    M = np.array([np.mean([got[n] for n in got if of[n] == p], 0) for p in people]).astype(np.float64); np.savez(f"{d}/ref_{set_}.npz", M=M.astype(np.float16), people=np.array(people)); old = np.load(f"{d}/maps_{set_}.npz"); assert [str(p) for p in old["people"]] == people; o = {}       # M: people x reference x (7 predicted, 7 measured) x channels x bands x delays
    for q, a in enumerate(("pred", "real")):
        O = old[f"raw|{a}"].astype(np.float64); g = lambda r, j: M[:, r, 7 * q + j].mean(0); o[a] = dict(raw_files_against_maps_py={s: [round(stats.like(g(0, j), O[:, j].mean(0)), 4), round(float(np.abs(np.tanh(g(0, j)) - np.tanh(O[:, j].mean(0))).max()), 3)] for j, s in enumerate(stats.SIG)}, average_against_recorded={s: round(stats.like(g(1, j), g(0, j)), 3) for j, s in enumerate(stats.SIG)}, significant_share={REFS[r]: {s: stats.share(M[:, r, 7 * q + j])["any"] for j, s in enumerate(stats.SIG)} for r in range(2)})
        o[a]["scalp"] = {REFS[r]: {tag: dict(zip(CH, [round(float(x), 3) for x in np.tanh(M[:, r, 7 * q + j][:, :, b][..., int(np.argmin(np.abs(D - dl)))].mean(2).mean(0))])) for tag, j, b, dl in (("alpha, visual cortex, 8 s", 0, [4, 5], 8.05), ("alpha, thalamus, 4 s", 5, [4, 5], 4.05), ("theta, global signal, 4 s", 6, [1, 2], 4.05))} for r in range(2)}
    n = len(people); o["model_vs_real"] = {REFS[r]: {w: {s: stats.jack(lambda i: stats.like(f(M[i, r, j].mean(0)), f(M[i, r, 7 + j].mean(0))), n) for j, s in enumerate(stats.SIG)} for w, f in (("all cells", lambda m: m), ("scalp pattern only", stats.scalp))} for r in range(2)}
    json.dump(o, open(f"{d}/ref_{set_}.json", "w"), indent=1); print(json.dumps({k: v for k, v in o.items() if k != "model_vs_real"})[:3500]); print(json.dumps(o["model_vs_real"])); print("REF_DONE", f"{time.time() - t0:.0f}s")
