"""UnEBOLT (commit 09a3828) on any split, their training loop, loss, sampler and epoch rule unchanged.
python une_run.py SET SPLIT_NAME SPLIT_JSON OUT.npz [nb_roi 65] [seed] [epochs]
SPLIT_JSON: {"train": [...], "val": [...], "test": [...]}. We only (a) feed windows cut on the fly from per-scan arrays and
(b) replace evaluate() so test and validation predictions are kept per scan. Test scores are never used for selection."""
import json, os, random, sys, time
sys.path.insert(0, "/data/rivals/UnEBOLT"); os.chdir("/data/rivals/UnEBOLT")
import numpy as np, torch, yaml
SET, NAME, SPLIT, OUT = sys.argv[1:5]; NROI = int(sys.argv[5]) if len(sys.argv) > 5 else 65; SEED = int(sys.argv[6]) if len(sys.argv) > 6 else 12345
EPOCHS = int(sys.argv[7]) if len(sys.argv) > 7 else 20
sp = json.loads(open(SPLIT).read()) if os.path.exists(SPLIT) else json.loads(SPLIT)
ALIGN = os.environ.get("ALIGN", "")                                      # "" = as released; "ea" = CABLE's causal alignment first
random.seed(SEED)

class Windows(torch.utils.data.Dataset):
    def __init__(self, scans):
        self.s = []; self.idx = []
        for i, n in enumerate(scans):
            z = np.load(f"/data/arr/{SET}{ALIGN}/{n}.npz"); self.s.append((torch.from_numpy(z["eeg"]), z["ev"], torch.from_numpy(z["y65"][z["sel"]][:, :NROI])))
            self.idx += [(i, k) for k in range(len(z["sel"]))]
        self.names = scans; self.n = [len(a[1]) for a in self.s]
    def __len__(self): return len(self.idx)
    def __getitem__(self, j):
        i, k = self.idx[j]; x, ev, y = self.s[i]; w = x[:, ev[k] - 3200:ev[k] + 1]
        return (w - w.mean(1, keepdim=True))[:, :3200], y[k]
DS = {k: Windows(sp[k]) for k in ("train", "val", "test")}
from dataset_maker import get_datasets
get_datasets.prepare_full_dataloader = lambda args: (DS["train"], DS["test"], DS["val"])
import engine, utils
_ev = engine.evaluate; LOG = {"val_loss": [], "test": [], "val": [], "t": []}; BEST = {}
seven = [int(v) for v in np.load(f"/data/arr/{SET}/{sp['test'][0]}.npz")["seven"]]
@torch.no_grad()
def predict(ds, model, device, chans):
    model.eval(); out = []
    for i in range(0, len(ds), 128):
        x = torch.stack([ds[j][0] for j in range(i, min(i + 128, len(ds)))]).float().to(device) / 100
        out.append(model(x.view(x.shape[0], 26, 16, 200), input_chans=chans, input_chans_spect=None).cpu())
    return torch.cat(out).numpy()
def ev(loader, model, device, header="Test:", ch_names=None, **more):      # stands in for the function of UnEBOLT's engine.py; more: criterion, metrics, is_binary
    ch = utils.get_input_chans(ch_names)
    if header == "Val:":
        r = _ev(loader, model, device, header=header, ch_names=ch_names, **more)
        if not LOG["val_loss"] or r["loss"] < min(LOG["val_loss"]): BEST.update({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})      # weights of the chosen epoch, kept for the personal test
        LOG["val_loss"].append(r["loss"]); LOG["val"].append(predict(DS["val"], model, device, ch)); return r
    p = predict(DS["test"], model, device, ch); LOG["test"].append(p); LOG["t"].append(time.time())
    return dict(corr=0.0, mse=0.0, loss=0.0, conn_spatial_corr=0.0, conn_mse=0.0, f1_025=0.0, f1_05=0.0)
engine.evaluate = ev
tag = f"{SET}{ALIGN}_{NAME}_{NROI}_{SEED}"; work = f"/data/work/{tag}"; os.makedirs(work + "/ck", exist_ok=True); os.makedirs(work + "/log", exist_ok=True)
yaml.safe_dump(sp, open(f"{work}/split.yaml", "w"))
sys.argv = ["main.py", "--batch_size", "64", "--epochs", str(EPOCHS), "--pretrained_weights", "/data/ck/labram-base.pth", "--nb_roi", str(NROI), "--difumo_dim", "64",
            "--labels_roi", "full64", "--dataset", "VU", "--train_test_mode", "interscan", "--split_file", f"{work}/split.yaml", "--output_dir", f"{work}/ck/",
            "--log_dir", f"{work}/log/", "--no_save_ckpt", "--seed", str(SEED), "--num_workers", os.environ.get("NW", "2")] + (["--warmup_epochs", "1"] if EPOCHS < 6 else [])
import main as M
t0 = time.time(); M.main(M.get_args()); best = int(np.argmin(LOG["val_loss"]))
def split_scans(ds, a):
    o, d = 0, {}
    for n, k in zip(ds.names, ds.n): d[n] = a[o:o + k]; o += k
    return d
res = {"best_epoch": best, "val_loss": np.array(LOG["val_loss"]), "seconds": time.time() - t0, "gpu_gb": torch.cuda.max_memory_allocated() / 2**30}
def rs(p, y): return [float(np.corrcoef(p[:, i], y[:, i])[0, 1]) for i in range(p.shape[1])]
summ = {}
for part in ("test", "val"):
    P = split_scans(DS[part], LOG[part][best]); seven_ep = split_scans(DS[part], np.stack(LOG[part], 1)[:, :, [i for i in seven if i < NROI]])
    for i, n in enumerate(DS[part].names):
        y = DS[part].s[i][2].numpy(); res[f"{part}|{n}|p"] = P[n].astype(np.float32); res[f"{part}|{n}|ep7"] = seven_ep[n].astype(np.float32); res[f"{part}|{n}|sel"] = np.load(f"/data/arr/{SET}/{n}.npz")["sel"]
        summ[f"{part}|{n}"] = float(np.mean(rs(P[n][:, :64], y[:, :64])))
os.makedirs(os.path.dirname(OUT), exist_ok=True); np.savez(OUT, **res); os.makedirs("/data/out/une_ck", exist_ok=True); torch.save(BEST, f"/data/out/une_ck/{tag}.pt")
print("RESULT", json.dumps(dict(tag=tag, best_epoch=best, seconds=round(res["seconds"]), gpu_gb=round(res["gpu_gb"], 1), val=float(np.mean([v for k, v in summ.items() if k.startswith("val")])), test=float(np.mean([v for k, v in summ.items() if k.startswith("test")])))))
