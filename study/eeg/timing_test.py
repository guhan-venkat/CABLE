"""Known-answer test of the timing, from the export file to the score. Made-up recordings only.
The EEG is noise whose loudness changes with every volume: loud[k] during volume k. Two made-up regions follow it with known delays: Cuneus at volume k is loud[k - 1], the volume that ends at
trigger k, and Thalamus is loud[k - 3]. So the loudness of the last TR of the window that is paired with volume k must give Cuneus at lag 0, and the loudness two TRs earlier must give Thalamus.
  python timing_test.py nb FOLDER      NeuroBOLT's loader and our scoring (b9analyze.nb_scores)            NeuroBOLT environment
  python timing_test.py un FOLDER      our une_prep.py and the data and scoring parts of une_run.py        UnEBOLT environment
FOLDER is a scratch folder. Places are set by NEUROBOLT, UNEBOLT, RUNNER (folder of une_prep.py and une_run.py) and ANALYZE (b9analyze.py)."""
import os, sys, json, types, re
os.environ.setdefault("OMP_NUM_THREADS", "3"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import numpy as np, pandas as pd, mne
from pathlib import Path
from scipy.signal import butter, filtfilt
mne.set_log_level("ERROR"); np.seterr(invalid="ignore", divide="ignore"); who, B = sys.argv[1], sys.argv[2]; G = os.environ.get
NEURO, UNE, RUN, ANA = G("NEUROBOLT", "/data/audit/rivals/NeuroBOLT"), G("UNEBOLT", "/data/audit/rivals/UnEBOLT"), G("RUNNER", "/data/code/audit_rivals/gpu"), G("ANALYZE", "/data/code/bridge009/b9analyze.py")
VU = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fpz Fz Cz Pz POz Oz FT9 FT10 TP9 TP10".split(); AUX = ["EOG1", "EOG2", "EMG1", "EMG2", "EMG3", "ECG"]; BAD = []
lab = [f"region {i}" for i in range(64)] + ["global signal", "global signal clean"]
for i, n in ((59, "Cuneus"), (44, "Heschl’s gyrus"), (57, "Middle frontal gyrus anterior"), (53, "Precuneus anterior"), (24, "Putamen"), (46, "Thalamus")): lab[i] = n     # places in the authors' files
def make(root, stem, TR, n, seed):
    os.makedirs(root + "/EEG", exist_ok=True); os.makedirs(root + "/fMRI_difumo", exist_ok=True); rng = np.random.default_rng(seed); sf = 250.; b, a = butter(4, .08 / (.5 / TR)); z = filtfilt(b, a, rng.normal(size=n + 40))[20:20 + n]; loud = np.exp(.5 * z / z.std())
    T = int(round(n * TR * sf)); k = np.clip(np.floor(np.arange(T) / sf / TR + 1e-9).astype(int), 0, n - 1); x = rng.normal(size=(26, T)) * 10 * loud[k]; raw = mne.io.RawArray(np.vstack([x, np.zeros((6, T))]) * 1e-6, mne.create_info(VU + AUX, sf, "eeg"))
    raw.set_annotations(mne.Annotations(np.arange(n) * TR, 0, ["R149"] * n)); mne.export.export_raw(f"{root}/EEG/{stem}_eeg.set", raw, fmt="eeglab", overwrite=True)
    Y = rng.normal(size=(n, len(lab))) * .3; Y[:, 59] = loud[np.maximum(np.arange(n) - 1, 0)] * 100 + 5000; Y[:, 46] = loud[np.maximum(np.arange(n) - 3, 0)] * 100 - 300; pd.DataFrame(Y, columns=lab).to_pickle(f"{root}/fMRI_difumo/{stem}_difumo64_roi.pkl")
def lags(s, y, K=3): return {k: round(float(np.corrcoef(s[max(0, k):len(s) + min(0, k)], y[max(0, -k):len(y) - max(0, k)])[0, 1]), 3) for k in range(-K, K + 1)}
def loudness(X, TR, back): m = int(round(TR * 200)); e = X.shape[-1] - back * m; return np.sqrt((X[..., e - m:e] ** 2).mean((-1, -2)))
def verdict(what, r): ok = r[0] > .999 and max(r, key=r.get) == 0; ok or BAD.append(what); print("  ok  " if ok else "  FAIL", what, "r by lag", r)
def swap(src, pat, new, least=1): out, n = re.subn(pat, lambda m: new, src, flags=re.M); assert n >= least, f"{pat} is no longer in the runner: fix this test before trusting it"; return out
S = ["sub91-scan01", "sub92-scan01", "sub93-scan01", "sub94-scan01", "sub94-scan02"]; SP = dict(train=S[:1], val=S[1:3], test=S[3:])
for set_, TR, n in (("c3", 2.1, 286), ("c4", 2.0, 170)):
    root = f"{B}/{who}_{set_}"; w = n - 8; [make(root, s, TR, n, i) for i, s in enumerate(S)]
    if who == "nb":
        sys.path.insert(0, NEURO); from dataset_maker import get_datasets
        pd.DataFrame({"scan_name": S, **{p: [int(s in SP[p]) for s in S] for p in SP}}).to_excel(root + "/split.xlsx", sheet_name="fold1", index=False); res = {}
        for roi, key, back in (("Cuneus", "cuneus", 0), ("Thalamus", "thalamus", 2)):
            tr, te, va = get_datasets.prepare_full_dataloader(types.SimpleNamespace(prepro_datapath=None, dataset_root=root, TR=TR, mri_sync_event="R149", split_index_sheet=root + "/split.xlsx", labels_roi=roi, save_input_tensor=False))
            X, y = te.tensors[0].numpy(), te.tensors[1].numpy(); s = loudness(X, TR, back); assert len(X) == 2 * w, len(X); res[key] = (s, y); [verdict(f"NeuroBOLT loader, TR {TR}, {roi}, scan {i + 1}", lags(s[i * w:(i + 1) * w], y[i * w:(i + 1) * w])) for i in (0, 1)]
        ns = {"__file__": ANA, "__name__": "x"}; exec(compile(open(ANA).read(), "b9analyze.py", "exec"), ns); d = Path(root + "/pred"); d.mkdir(exist_ok=True)
        def score(spoil):
            for k in ns["ROIS"]:
                s, y = res["thalamus" if k == "thalamus" else "cuneus"]; out = {}
                for i, sc in enumerate(SP["test"]): p = s[i * w:(i + 1) * w].astype(float).copy(); p[spoil] = 1e3; out[sc] = dict(p=p.tolist(), t=y[i * w:(i + 1) * w].astype(float).tolist())
                (d / f"x__{k}.json").write_text(json.dumps(out))
            return min(ns["nb_scores"](["x"], d)["x"].values())
        a, b_, c = score([]), score([0, 1, 2, 3]), score([4]); ok = a > .999 and b_ > .999 and c < .5; ok or BAD.append("scoring starts at volume 12"); print("  ok  " if ok else "  FAIL", f"scoring starts at volume 12: r {a:.3f}; volumes 8 to 11 spoiled {b_:.3f}; volume 12 spoiled {c:.3f}")
    else:
        import torch; arr = f"{B}/arr/"; [os.path.exists(f"{arr}{set_}/{s}.npz") and os.remove(f"{arr}{set_}/{s}.npz") for s in S]
        src = swap(swap(swap(open(RUN + "/une_prep.py").read(), r"^ROOT = .*$", f"ROOT = {dict(nb=root, c3=root, c4=root)!r}"), r"/data/rivals/UnEBOLT", UNE), r"/data/arr/", arr); keep = sys.argv; sys.argv = ["une_prep.py", set_] + S; exec(compile(src, "une_prep.py", "exec"), {"__name__": "x"}); sys.argv = keep
        r = swap(open(RUN + "/une_run.py").read(), r"/data/arr/", arr); part = r[r.index("class Windows"):r.index("DS = {k")] + r[r.index("def split_scans"):r.index("res = {")] + r[r.index("def rs("):r.index("summ = {}")]; ns = dict(np=np, torch=torch, SET=set_, ALIGN="", NROI=65); exec(compile(part, "une_run.py", "exec"), ns); ds = ns["Windows"](SP["test"])
        W = [ds[j] for j in range(len(ds))]; X, Y = np.stack([q[0].numpy() for q in W]), np.stack([q[1].numpy() for q in W]); P = np.zeros_like(Y); P[:, 59], P[:, 46] = loudness(X, TR, 0), loudness(X, TR, 2)
        for i, (sc, p) in enumerate(ns["split_scans"](ds, P).items()):
            y = ds.s[i][2].numpy(); assert len(p) == w, len(p); q = ns["rs"](p, y); [verdict(f"UnEBOLT path, TR {TR}, {nm}, scan {i + 1}, the runner's own score {q[c]:.3f}", lags(p[:, c], y[:, c])) for nm, c in (("Cuneus", 59), ("Thalamus", 46))]
        z = np.load(f"{arr}{set_}/{S[3]}.npz"); names = [str(z["cols"][int(v)]) for v in z["seven"]]; ok = names == ["Cuneus", "Heschl’s gyrus", "Middle frontal gyrus anterior", "Precuneus anterior", "Putamen", "Thalamus", "global signal clean"]; ok or BAD.append("seven columns"); print("  ok  " if ok else "  FAIL", "the seven scored columns by name", names)
print("VERDICT", "PASS" if not BAD else f"FAIL: {BAD}"); sys.exit(bool(BAD))
