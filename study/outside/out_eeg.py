"""Checkerboard EEG recorded outside the scanner (out) or inside with the scanner off (off): raw .set at 5 kHz -> cleaned EEG at 250 Hz on virtual volumes.  EEG only.
    python out_eeg.py PROCS [regex of recording names]        writes /data/outside/eeg/{rec}.npz and eeg/log/{rec}.json, in the layout of /data/nat/eeg

Same as the EEG recorded during fMRI (twoday/nat_eeg.py and its clean768.py, both used unchanged): drift, 85 Hz low-pass, 250 Hz, 0.5 Hz high-pass, bad-channel rules and splines, notches at 18.10,
36.19 and 54.29 Hz, FCz reference. Left out: the gradient step (no gradients). The heartbeat step runs only on `off` (static field), as in the inside chain, three rounds with the bad-channel rule.
One step that the inside EEG does not need: the outside room was not shielded, so its mains line is taken out (LINE below, both kinds, nothing below 58 Hz is touched).
Time zero: a run has 98 virtual volumes of 2.1 s. Virtual volume 0 starts `offset` before the stimulus marker S 1; the offset is the person's own, from the runs with fMRI (first volume to S 1)."""
import json, os, re, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); warnings.filterwarnings("ignore"); sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.signal import iirnotch, filtfilt
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "lib")]
import recs, nat_eeg as E, setio
C = E.C; OUT = Path(os.environ.get("OUT_EEG", "/data/outside/eeg")); NV, TR, FS, Q = 98, 10500, 5000, 20; M = 20 * FS; LINE = tuple(float(v) for v in os.environ.get("LINE", "60").split(",") if v)
def offsets():
    """samples from the first volume to S 1: median over the person's runs with fMRI that pass the motion rule (runs_used.json of the two-day protocol); people without such a run get the median person"""
    L = {f.stem: json.load(open(f)) for f in Path("/data/nat/eeg/log").glob("*-checker.json")}; S = {r["run"]: r["s1"][0] for r in E.N.runs() if r["task"] == "checker"}; used = set(json.load(open(HERE / "runs_used.json"))["runs"]); o = {}
    for n in L:
        if n in used: o.setdefault(E.N.person(n), []).append(S[n] - L[n]["p0"])
    o = {p: float(np.median(v)) for p, v in o.items()}; return {f"nat{k:02d}": int(round(o.get(f"nat{k:02d}", np.median(list(o.values()))))) for k in range(1, 23)}
def mains(y):
    for f in LINE: y = filtfilt(*iirnotch(f, f / 2., fs=250), y, axis=-1)
    return y
def clean(X, names, s0, heart):
    """X: samples x 64 in steps of 0.5 uV; s0: sample of virtual volume 0. Returns 61 channels x 51,450 samples in uV, the ECG, beats, bad channels, log"""
    a = max(0, s0 - M); a += (s0 - a) % Q; b = min(len(X), s0 + NV * TR + M); Y, clip = [], []
    for c in range(X.shape[1]): r = np.asarray(X[a:b, c]); f = (r >= 32767) | (r <= -32767); x = r * .5; x = x - C.box(C.box(x, TR), TR); Y.append(C.oaconvolve(np.pad(x, 600, mode="edge"), C.LP, mode="valid")[::Q]); clip.append(float(f[s0 - a:s0 - a + NV * TR].mean()))
    Y = np.array(Y); m = (s0 - a) // Q; e = m + NV * TR // Q; ix = [names.index(c) for c in E.SCALP]; clip = np.array(clip)[ix]; ecg = C.hp(Y[names.index("ECG")]); C0 = mains(C.hp(Y[ix])); assert C0.shape[1] >= e, (C0.shape, e)
    s = np.median(np.abs(C0[:, m:e]), 1); good = (clip <= C.RULES["rail"]) & (s > .1 * np.median(s)) & (s < 10 * np.median(s)); why = {c: ["rail" if v > C.RULES["rail"] else "dead"] for c, v, ok in zip(E.SCALP, clip, good) if not ok}; beats, r = {}, np.zeros(0)
    for _ in range(3):
        g = np.flatnonzero(good); h = np.zeros_like(C0)
        if heart: r, beats = C.heartbeats(ecg, C0[g], m, e); h[g], q = C.heart(C0[g], r, m, e); beats["comps"] = q
        Z = C0 - h; new, *stats = C.bad_channels(Z, clip, good, m, e); why = {**new, **why}; good = np.array([c not in why for c in E.SCALP])
    j = np.flatnonzero(~good)
    if len(j): Z[j] = C.predict(Z, good, j)
    bad = [c for c in E.SCALP if c in why]; log = dict(beats, bad={c: why[c] for c in bad}, clip={c: round(float(v), 4) for c, v in zip(E.SCALP, clip) if v > 5e-4}, before_s=round((s0 - a) / FS, 1)); log.update({t: np.round(v, 2).tolist() for t, v in zip(("loudness", "to_pred", "corr_pred"), stats)}); return E.notch(Z[:, m:e]), ecg[m:e], (r - m) / 250., bad, log
def one(a):
    r, off = a; f = OUT / f"{r['rec']}.npz"; t0 = time.time()
    if f.exists(): return json.dumps(dict(id=r["rec"], skipped=True))
    try:
        x = setio.data(r["path"] + ".set"); assert x.shape[1] == 64 == len(r["names"]) and len(r["s1"]) == 1; s0 = r["s1"][0] - off; Y, ecg, b, bad, log = clean(E.Bits(x), r["names"], s0, r["kind"] == "off"); (OUT / "log").mkdir(parents=True, exist_ok=True); t = f"{f}.part.npz"
        np.savez(t, eeg=(Y * 1e-6).astype(np.float32), ecg=(ecg * 1e-6).astype(np.float32), sfreq=250., channels=np.array(E.SCALP), trig=np.arange(NV) * 2.1, rpeaks=b, bad=np.array(bad, dtype="U4"), s1=off / FS, rest=(np.array(r["rest"]) - s0) / FS, flick=(np.array(r["flick"]) - s0) / FS)
        log = dict(id=r["rec"], n=Y.shape[1], offset=off, s0=s0, line=LINE, **log); json.dump(log, open(OUT / f"log/{r['rec']}.json", "w"), default=float); os.replace(t, f); return json.dumps({**{k: v for k, v in log.items() if k not in ("loudness", "to_pred", "corr_pred")}, "s": round(time.time() - t0)}, default=float)
    except Exception as e: import traceback; return json.dumps(dict(id=r["rec"], error=repr(e)[:300], tb=traceback.format_exc()[-900:]))
if __name__ == "__main__":
    import multiprocessing as mp
    O = offsets(); json.dump(O, open(OUT.parent / "offsets.json", "w")); print("offsets in s", {p: round(v / FS, 4) for p, v in O.items()}, flush=True); R = [(r, O[r["person"]]) for r in recs.recs() if len(sys.argv) < 3 or re.search(sys.argv[2], r["rec"])]
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=8) as pool:
        for i, l in enumerate(pool.imap_unordered(one, R), 1): print(f"{i}/{len(R)}", l, flush=True)
    print("STAGE_DONE out_eeg", flush=True)
