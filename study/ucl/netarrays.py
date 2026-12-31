"""UCL set: one array file per scan for the raw-EEG networks (SPaRCNet, SIREN, UnEBOLT), made with UnEBOLT's own loader steps.
The same lines as ../fair/gpu/une_prep.py, which knows only the TRs 2.1 and 2.0; here TR = 2.16. Copy the result to /data/arr/ucl for ../fair/nets.py.
Run it with UnEBOLT's package versions: Python 3.9, numpy 1.23.5, pandas 1.5.3, scipy 1.10.0, mne 1.3.1; repository at 09a3828.
    python netarrays.py UNEBOLT_REPO UCL_DIR [STEM...]    ->  UCL_DIR/arr/{stem}.npz : eeg (26 x T, 200 Hz, uV), ev (trigger samples),
                                                              sel (volumes with a full 16 s window), y65 (volumes x 65), cols, seven"""
import os, sys, tempfile, types, warnings; warnings.filterwarnings("ignore")
repo, U = sys.argv[1:3]; sys.path.insert(0, repo)
import numpy as np, pandas as pd, mne; mne.set_log_level("ERROR")
from pathlib import Path
from dataset_maker import hf_data, preproc
from dataset_maker.get_datasets import download_vu_dataset
TR = 2.16; CH = "FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 FPZ FZ CZ PZ POZ OZ FT9 FT10 TP9 TP10".split()
SEVEN = ["Cuneus", "Heschl’s gyrus", "Middle frontal gyrus anterior", "Precuneus anterior", "Putamen", "Thalamus", "global signal clean"]
root = tempfile.mkdtemp(); os.symlink(f"{U}/nbfmt/EEG", f"{root}/EEG_set"); os.symlink(f"{U}/nbfmt/fMRI_difumo", f"{root}/fMRI_difumo64"); Path(U, "arr").mkdir(exist_ok=True)     # the folder names their loader looks for
for stem in sys.argv[3:] or sorted(p.name[:-8] for p in Path(U, "nbfmt/EEG").glob("*_eeg.set")):
    raw, df, lab = download_vu_dataset(stem[3:5], stem[-2:], root, output_eegmneraw=True, difumo_dim=64); raw.load_data(); raw.filter(l_freq=0.5, h_freq=None); names = [n.replace("'", "").upper() for n in raw.ch_names]; assert names == CH, names
    low = {str(x).lower().replace("'", "’"): i for i, x in enumerate(lab)}; glob_ = low["global signal clean"]; rois = [i for i, x in enumerate(lab) if "global signal" not in str(x).lower()]; assert len(rois) == 64; cols = [str(lab[i]) for i in rois] + ["global signal clean"]
    Y = df.to_numpy()[:, rois + [glob_]].astype(float); frame = pd.DataFrame(np.concatenate([Y, Y[:, :2]], 1)); Yn = hf_data._process_fmri_series(frame, list(range(67)), types.SimpleNamespace(labels_roi="full64", TR=TR))      # their filter and scaling; the two dummy columns are dropped by them
    d, ep = preproc.epoching_seq2one(raw, Yn, -16, 0, "R149", ifnorm=0, crop=3200); x = raw.get_data() * 1e6; ev = ep.events[:, 0] - raw.first_samp; sel = np.asarray(ep.selection)
    k = len(sel) // 2; w = x[:, ev[k] - 3200:ev[k] + 1]; w = (w - w.mean(1, keepdims=True))[:, :3200]; err = np.abs(w - d["eeg"][k]).max(); assert err < 1e-6, err; l2 = {c.lower().replace("'", "’"): i for i, c in enumerate(cols)}; seven = [l2[r.lower()] for r in SEVEN]
    np.savez(f"{U}/arr/{stem}.npz", eeg=x.astype(np.float32), ev=ev, sel=sel, y65=Yn.T.astype(np.float32), cols=cols, seven=seven); print(stem, x.shape, "windows", len(sel), "first", sel[0], "volumes", Yn.shape[1], "window error %.1e" % err, "seven", seven, flush=True)
