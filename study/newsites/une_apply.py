"""An UnEBOLT that is already trained, applied to recordings of another site, nothing trained (K2).
    /data/une/bin/python une_apply.py WEIGHTS.pt OUT.npz SET=FOLDER [SET=FOLDER ...]          FOLDER: arrays of une_prep.py; every scan in it is predicted
Windows, scaling and channel order are those of ../fair/gpu/une_run.py. OUT: SET:scan -> volumes 12 to the end x 7, and "chan": the 26 electrodes."""
import os, sys; from pathlib import Path
sys.path.insert(0, "/data/rivals/UnEBOLT"); os.chdir("/data/rivals/UnEBOLT")
import numpy as np, torch
CK, OUT, SETS = sys.argv[1], sys.argv[2], [a.split("=") for a in sys.argv[3:]]; sys.argv = ["main.py", "--nb_roi", "65", "--no_save_ckpt"]
import main as M, utils
A = M.get_args(); dev = torch.device("cuda"); chans = utils.get_input_chans(M.VU_CH_NAMES); m = M.get_models(A); m.load_state_dict(torch.load(CK, map_location="cpu")); m.to(dev).eval(); res = {}
with torch.no_grad():
    for d, folder in SETS:
        for f in sorted(Path(folder).glob("*.npz")):
            z = np.load(f); x, ev, sel = torch.from_numpy(z["eeg"]), z["ev"], z["sel"]; seven = [int(v) for v in z["seven"]]; keep = sel >= 12; ev, sel = ev[keep], sel[keep]; assert x.shape[0] == 26 and np.array_equal(sel, np.arange(12, len(z["y65"]))), f
            w = lambda k: (lambda v: (v - v.mean(1, keepdim=True))[:, :3200])(x[:, ev[k] - 3200:ev[k] + 1]); p = [m((torch.stack([w(k) for k in range(i, min(i + 128, len(ev)))]).float().to(dev) / 100).view(-1, 26, 16, 200), input_chans=chans, input_chans_spect=None).cpu() for i in range(0, len(ev), 128)]
            res[f"{d}:{f.stem}"] = torch.cat(p).numpy()[:, seven].astype(np.float32)
        print(d, sum(k.startswith(d + ":") for k in res), "scans", flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True); np.savez(OUT, **res); print("APPLIED", OUT)
