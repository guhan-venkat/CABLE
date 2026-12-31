"""Last step for the network inputs in NeuroBOLT's format, as done for ds003768 and ds000116 in b9nb3.py (add_dummy_aux, repickle): six
auxiliary channels of zeros and the fMRI tables written by an old pandas and numpy. Without the first their loader stops ("Channel(s)
EOG1, ... not found"); without the second their pandas cannot open the tables ("No module named numpy._core").
Run it with NeuroBOLT's own package versions: Python 3.10, numpy 1.24.3, pandas 2.0.3, mne 1.4.2, eeglabio 0.0.3.
    python netfiles.py UCL_DIR              UCL_DIR/nbfmt/{EEG,fMRI_difumo} are rewritten in place; safe to run twice"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, mne
AUX = ["EOG1", "EOG2", "EMG1", "EMG2", "EMG3", "ECG"]; U = Path(sys.argv[1]); assert np.__version__ < "2" and pd.__version__ < "3", "old numpy and pandas needed"
for p in sorted((U / "nbfmt/EEG").glob("*.set")):
    stem = p.name[:-8]; raw = mne.io.read_raw_eeglab(p, preload=True, verbose="ERROR"); new = "ECG" not in raw.ch_names
    if new:
        raw.add_channels([mne.io.RawArray(np.zeros((6, raw.n_times)), mne.create_info(AUX, raw.info["sfreq"], "eeg"), verbose="ERROR")], force_update_info=True)
        t = p.with_name(p.name.replace(".set", ".tmp.set")); mne.export.export_raw(str(t), raw, fmt="eeglab", overwrite=True, verbose="ERROR"); t.replace(p)
    n = len(raw.annotations); z = np.load(U / f"fmri/sub-{stem[3:5]}_run-1.npz"); d = pd.DataFrame(z["roi"][:n].astype(float), columns=[str(c) for c in z["roi_names"]]); d.to_pickle(U / f"nbfmt/fMRI_difumo/{stem}_difumo64_roi.pkl")
    print(stem, len(raw.ch_names), "channels", "(six added)" if new else "(already there)", "volumes", n, "table", d.shape, flush=True)
