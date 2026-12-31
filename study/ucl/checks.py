"""Checks of the UCL files. EEG against EEG, fMRI against fMRI, or shapes only: nothing here relates EEG to fMRI and nothing is scored.
    python checks.py caches UCL_CACHE3 REF_CACHE3      same keys, types and widths as a ds003768 cache; gaps; rows per volume and per 0.8 s bin
                                                       (Yraw and rebuilt, which ../build/build.py added on 12/29, are asked for even if the reference is older)
    python checks.py targets UCL_DIR                   Ynb from Yraw by a second road (own filter in the frequency domain), Y7 and Yall by the shared formula, Yraw against the fMRI file
    python checks.py same DIR_A DIR_B                  two cache3 folders, number for number (gaps included)
    python checks.py digest DIR                        a fingerprint of every array, to compare folders on two machines
    python checks.py hum UCL_DIR                       mains hum left in the EEG files
    python checks.py hold FINAL_DIR ALL_VOLUMES_DIR    why the first five volumes are held out (second folder made with UCL_HOLD=0)
    python checks.py load UCL_DIR FOLDS_JSON           open the set the way the model, the ridge and the network scripts do; shapes only"""
import glob, hashlib, json, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "4")
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; JNE = HERE.parent; TR = 2.16
sys.path += [str(p) for p in (JNE / "fmri", JNE / "fair/stub", HERE.parents[1] / "experiments/bridge009")]
SEVEN = ["cuneus", "heschl’s gyrus", "middle frontal gyrus anterior", "precuneus anterior", "putamen", "thalamus", "global signal clean"]
low = lambda L: [str(n).lower().replace("'", "’") for n in L]
corr = lambda A, B: [float(np.corrcoef(A[:, j], B[:, j])[0, 1]) for j in range(A.shape[1])]


def caches(A, B):
    fr = sorted(glob.glob(B + "/*.npz")); ref = [np.load(fr[0]), np.load(fr[-1])]; K = {k: (ref[0][k].dtype, ref[0][k].shape) for k in ref[0].files}; assert set(ref[1].files) == set(K); fs = sorted(glob.glob(A + "/*.npz")); bad = 0; print("reference keys", len(K), "| files", len(fs))
    for f in fs:
        z = np.load(f); nb, nv = len(z["valid"]), len(z["Ynb"]); want = set(K) | {"Yraw", "rebuilt"}; prob = [] if set(z.files) == want else [("keys", sorted(set(z.files) ^ want))]
        if nb != int(np.floor(nv * TR / .8 + 1e-9)): prob.append(("bins", nb, nv))
        for k in z.files:
            d, s = z[k].dtype, z[k].shape
            t, w = K.get(k, K["Ynb" if k == "Yraw" else "channels"])
            if d.kind != t.kind or (d.kind == "f" and d != t): prob.append((k, str(d), str(t)))
            if k in ("channels", "roi_names", "rebuilt"): continue
            if s[0] != (nv if k in ("Ynb", "Yraw", "mel_zp", "v26_mel_zp") else nb): prob.append((k, s, "rows"))
            if (k.startswith("v26_") or k in ("Y7", "Yall", "Ynb", "Yraw")) and s[1:] != w[1:]: prob.append((k, s, w))
        if low(z["roi_names"]) != low(ref[0]["roi_names"]): prob.append("region names")
        fam = [k for k in z.files if k.startswith("v26_") and not k.endswith("mel_zp")]; half = sum(int((np.isfinite(z[k]).any(1) & ~np.isfinite(z[k]).all(1)).sum()) for k in fam); m = np.isfinite(z["v26_mel_zp"]); first = int(np.argmax(m.all((1, 2, 3)))); gaps = [int((~np.isfinite(z[k])).sum()) for k in ("Ynb", "Y7", "Yall", "Yraw")]
        if half or not m[first:].all() or any(gaps): prob.append(("gaps", half, int((~m[first:]).sum()), gaps))
        bad += len(prob); print(f.split("/")[-1], "volumes", nv, "bins", nb, "channels", len(z["channels"]), "rebuilt", z["rebuilt"].tolist(), "| usable bins", round(float(np.isfinite(z["v26_cf2"]).all(1).mean()), 4), "| MEL full from volume", first, "| problems", prob or "none")
    print("PROBLEMS", bad)


def targets(U):
    from retarget import targets as shared
    from scipy.signal import butter, freqz
    worst = {}
    for f in sorted(glob.glob(U + "/fmri/*.npz")):
        r, z = np.load(f), np.load(f.replace("/fmri/", "/cache3/").replace("_run-1", "-run1")); n = len(z["Ynb"]); s = shared(r["roi"], r["roi_names"], n, TR)
        for k in ("Y7", "Yall", "Ynb"): worst[k] = max(worst.get(k, 0), float(np.abs(s[k] - z[k]).max()))
        # second road for Ynb: the zero-phase filter written as a multiplication with |H|^2 of the padded signal, no filtfilt
        X = z["Yraw"].astype(float); worst["Yraw"] = max(worst.get("Yraw", 0), float(np.abs(X - r["roi"][:n, [low(r["roi_names"]).index(q) for q in SEVEN]]).max())); p = 200; b, a = butter(5, .15 / (.5 / TR)); P = np.concatenate([2 * X[:1] - X[p:0:-1], X, 2 * X[-1:] - X[-2:-p - 2:-1]]); H = np.abs(freqz(b, a, 2 * np.pi * np.fft.rfftfreq(len(P)))[1]) ** 2
        T = np.fft.irfft(np.fft.rfft(P, axis=0) * H[:, None], len(P), axis=0)[p:p + n]; T = T - T.mean(0); T = T / np.quantile(np.abs(T), .95, axis=0); worst["r, second road"] = min(worst.get("r, second road", 1), min(corr(T[12:], z["Ynb"][12:].astype(float)))); worst["largest difference, volumes 12 on"] = max(worst.get("largest difference, volumes 12 on", 0), float(np.abs(T[12:] - z["Ynb"][12:]).max()))
    print("largest difference to the shared formula, and the second road for Ynb:", {k: float(f"{v:.3g}") if "r," not in k else round(v, 6) for k, v in worst.items()})


def digest(d):
    for f in sorted(glob.glob(d + "/*.npz")): z = np.load(f); print(f.split("/")[-1], " ".join(f"{k}:{hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest()[:10]}" for k in sorted(z.files)))


def same(a, b):
    n = eq = 0
    for f in sorted(glob.glob(a + "/*.npz")):
        x, y = np.load(f), np.load(b + "/" + f.split("/")[-1]); assert set(x.files) == set(y.files), (f, set(x.files) ^ set(y.files)); w = []
        for k in x.files:
            n += 1; e = np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f"); eq += e
            if not e and x[k].dtype.kind == "f": p, q = x[k].astype(float), y[k].astype(float); ok = np.isfinite(p) & np.isfinite(q); w.append((float(np.abs(p[ok] - q[ok]).max() / (np.nanstd(q) + 1e-12)), k, int((np.isfinite(p) != np.isfinite(q)).sum())))
        print(f.split("/")[-1], "identical" if not w else f"largest difference {max(w)[0]:.1e} SD in {max(w)[1]}, gaps in one only {sum(v[2] for v in w)}, arrays that differ {len(w)}")
    print("arrays", n, "identical", eq)


def hum(U):
    from scipy.signal import welch
    for f in sorted(glob.glob(U + "/eeg/*.npz")):
        z = np.load(f); fr, P = welch(z["eeg"].astype(float) * 1e6, 250, nperseg=1000); b = lambda lo, hi: P[:, (fr >= lo) & (fr <= hi)].sum(1) * .25; q = b(49, 51) / b(.5, 100); k = int(q.argmax()); print(f.split("/")[-1], "49-51 Hz as share of the 0.5-100 Hz power: median channel %.4f, highest %.3f in %s, %.1f uV" % (np.median(q), q[k], z["channels"][k], np.sqrt(b(49, 51)[k])))


def hold(A, B):
    from scipy.signal import butter, filtfilt
    b, a = butter(5, .15 / (.5 / TR)); flt = lambda Z: filtfilt(b, a, Z.T, axis=1).T[7:]; raw, fair, jump = [], [], []
    for f in sorted(glob.glob(B + "/fmri/*.npz")):
        p, q = np.load(f), np.load(f.replace(B, A)); k = [low(p["roi_names"]).index(r) for r in SEVEN]; X, Y = (z["roi"].astype(float)[5:, k] for z in (p, q)); t = np.linspace(-1, 1, len(X)); g = p["roi"].astype(float)[:, low(p["roi_names"]).index("global signal")]; jump.append((g[0] - g[20:].mean()) / g[20:].std())
        C = np.concatenate([np.c_[m, np.vstack([np.zeros((1, 6)), np.diff(m, axis=0)])] for m in (z["motion"].astype(float)[5:] for z in (p, q))] + [np.stack([t ** j for j in range(5)], 1)], 1); C = C / (np.linalg.norm(C, axis=0) + 1e-12); out = lambda Z: Z - C @ np.linalg.lstsq(C, Z, rcond=1e-10)[0]
        raw.append(corr(flt(X), flt(Y))); fair.append(corr(flt(out(X)), flt(out(Y))))
    print(len(raw), "people | global signal of volume 0 when nothing is held out, in SD of the later volumes: median %.0f, from %.0f to %.0f" % (np.median(jump), min(jump), max(jump)))
    for n, M in (("targets as made", raw), ("motion of both versions and polynomials taken out of both, volumes 5 on", fair)): print("  ", n, "| r with the final targets, median per signal", np.median(M, 0).round(3).tolist(), "lowest", np.min(M, 0).round(3).tolist())


def load(U, folds):
    """Opens every run through the readers of the shared scripts, with this set's folder and TR given here in memory.
    What a script needs to read this set: files sub-XX-run1.npz as for ds003768, TR 2.16 (2.1 would be 17.9 s off at volume 298), folds ucl_folds.json.
    ../model/cablea.py looks for the files in EVIDENCE/bridge009/ucl; a link to UCL_DIR is enough, as made here in a temporary folder"""
    U = Path(U).resolve(); F = json.loads(Path(folds).read_text()); runs = F["runs"]; os.environ["EVIDENCE"] = str(U.parent); sys.path += [str(JNE / "fair"), str(JNE / "model")]
    assert sorted(n for q in F["folds"] for n in q["test"]) == sorted(runs)
    import b9c3, b9lib, cablea, simple
    b9c3.ROOT = str(U / "cache3"); R = b9c3.load_ext("v26_"); assert sorted(r["run"] for r in R) == sorted(runs); print("registered reader:", len(R), "runs, rows of Ynb", sorted({len(r["Ynb"]) for r in R}), "| MEL", R[0]["mel"].shape); del R
    import tempfile
    fams = sorted({f for m in cablea.MEM.values() for f in m["fams"]}); cablea.EV = Path(tempfile.mkdtemp()); (cablea.EV / "ucl").symlink_to(U); E = cablea.source("ucl", fams); assert sorted(r["run"] for r in E) == sorted(runs) and {r["tr"] for r in E} == {TR}; b9lib.TR = TR; w = {}
    for r in E:
        v, row = cablea.vols(r); a = cablea.alertness(r); assert len(a) == len(r["valid"]) and np.isfinite(a).all() and v[0] == 12 and v[-1] == len(r["Ynb"]) - 1 and row[-1] < len(r["valid"]) and (np.diff(row) > 0).all() and r["Yraw"].shape == r["Ynb"].shape, r["run"]; w[r["run"]] = (int(row[0]), int(row[-1]), len(r["valid"]))
    X = {m: b9lib.featurize(E[0], c).shape for m, c in cablea.MEM.items()}; print("cablea.source:", len(E), "runs,", len(fams), "families | rows of the volumes 12 to the end:", sorted(set(w.values())), "| members that assemble:", len(X), "of", len(cablea.MEM), X)
    import mne
    simple.SETS["ucl"] = (U / "nbfmt/EEG", TR); worst, far = 1, 0
    for n in runs:
        z = np.load(U / f"arr/{n}.npz"); y = np.load(U / f"cache3/sub-{n[3:5]}-run1.npz")["Ynb"]; sel, ev, x = z["sel"], z["ev"], z["eeg"]                    # what ../fair/nets.py asserts when it opens a scan
        assert len(y) == len(z["y65"]) and np.array_equal(sel[sel >= 12], np.arange(12, len(y))) and x.shape[0] == 26 and np.isfinite(x).all() and ev.min() >= 3200 and ev.max() <= x.shape[1] and len(ev) == len(sel), n
        e, q = np.load(U / f"eeg26/{n}.npz"), mne.io.read_raw_eeglab(U / f"nbfmt/EEG/{n}_eeg.set", preload=True, verbose="ERROR"); d = q.get_data() * 1e6; far = max(far, float(np.abs(d[:26] - e["eeg"]).max())); assert not d[26:].any() and q.ch_names[:26] == e["channels"].tolist() and len(e["trig"]) == len(y) and np.abs(q.annotations.onset - e["trig"]).max() < 1e-6, n
        if n in runs[:3]: q, t = simple.eeg200("ucl", n); assert len(t) == len(y); worst = min(worst, min(corr(q.T[400:-400], x.T[400:-400])))
    print("network arrays:", len(runs), "scans pass what nets.py asserts | the ridge baseline's own loader gives the same EEG (first three scans): lowest r", round(worst, 6), "| eeg26 against the network files: largest difference %.1e uV" % far); print("LOAD_OK")


if __name__ == "__main__": dict(caches=caches, targets=targets, same=same, digest=digest, hum=hum, hold=hold, load=load)[sys.argv[1]](*sys.argv[2:])
