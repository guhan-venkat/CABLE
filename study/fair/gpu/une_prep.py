"""Per-scan arrays for the raw-EEG networks, made with UnEBOLT's own loader steps (run in its environment).
python une_prep.py nb|c3|c4|ucl STEM...   ->  $ARR (default /data/arr)/{set}/{stem}.npz : eeg (26 x T, 200 Hz, uV), ev (trigger samples), sel (volumes
with a full 16 s window), y65 (volumes x 65: 64 DiFuMo regions + cleaned global signal, their filter and scaling).
EVIDENCE: folder with bridge009/{ds003768,ds000116}/nbfmt made by build.py from the final cleaning. UNEREPO: UnEBOLT's code."""
import sys, os, types
sys.path.insert(0, os.environ.get("UNEREPO", "/data/rivals/UnEBOLT"))
import numpy as np, pandas as pd, mne
mne.set_log_level("ERROR")
from dataset_maker import hf_data, preproc
from dataset_maker.get_datasets import download_vu_dataset
B9 = os.environ["EVIDENCE"] + "/bridge009" if "EVIDENCE" in os.environ else None      # no default: the old exports must not be used by accident
ROOT = {"nb": "/data/hf", "c3": f"{B9}/ds003768/nbfmt", "c4": f"{B9}/ds000116/nbfmt"}
CH = ['FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'FPZ', 'FZ', 'CZ', 'PZ', 'POZ', 'OZ', 'FT9', 'FT10', 'TP9', 'TP10']
SEVEN = ["Cuneus", "Heschl’s gyrus", "Middle frontal gyrus anterior", "Precuneus anterior", "Putamen", "Thalamus", "global signal clean"]
def one(set_, stem):
    out = f"{os.environ.get('ARR', '/data/arr')}/{set_}/{stem}.npz"
    if os.path.exists(out): return
    root = ROOT[set_]
    if not os.path.isdir(f"{root}/EEG_set"): os.symlink(f"{root}/EEG", f"{root}/EEG_set")
    if not os.path.isdir(f"{root}/fMRI_difumo64"): os.symlink(f"{root}/fMRI_difumo", f"{root}/fMRI_difumo64")
    s, c = stem[3:5], stem[-2:]
    raw, df, lab = download_vu_dataset(s, c, root, output_eegmneraw=True, difumo_dim=64)
    raw.load_data(); raw.filter(l_freq=0.5, h_freq=None)
    names = [n.replace("'", "").upper() for n in raw.ch_names]; assert names == CH, names
    low = {str(x).lower().replace("'", "’"): i for i, x in enumerate(lab)}
    glob = low["global signal clean"]; rois = [i for i, x in enumerate(lab) if "global signal" not in str(x).lower()]; assert len(rois) == 64
    cols = [str(lab[i]) for i in rois] + ["global signal clean"]
    Y = df.to_numpy()[:, rois + [glob]].astype(float)
    a = types.SimpleNamespace(labels_roi="full64", TR=2.0 if set_ == "c4" else 2.1)
    frame = pd.DataFrame(np.concatenate([Y, Y[:, :2]], 1)); Yn = hf_data._process_fmri_series(frame, list(range(67)), a)     # their filter + scaling; two dummies dropped by them
    d, ep = preproc.epoching_seq2one(raw, Yn, -16, 0, "R149", ifnorm=0, crop=3200)
    x = raw.get_data() * 1e6; ev = ep.events[:, 0] - raw.first_samp; sel = np.asarray(ep.selection)
    k = len(sel) // 2; w = x[:, ev[k] - 3200:ev[k] + 1]; w = (w - w.mean(1, keepdims=True))[:, :3200]
    err = np.abs(w - d["eeg"][k]).max(); assert err < 1e-6, err                                                       # our lazy window equals theirs
    l2 = {c_.lower().replace("'", "’"): i for i, c_ in enumerate(cols)}; seven = [l2[r.lower()] for r in SEVEN]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, eeg=x.astype(np.float32), ev=ev, sel=sel, y65=Yn.T.astype(np.float32), cols=cols, seven=seven)
    print(stem, x.shape, "windows", len(sel), "first", sel[0], "volumes", Yn.shape[1], "window error %.1e" % err, "seven", seven, flush=True)
for st in sys.argv[2:]: one(sys.argv[1], st)
