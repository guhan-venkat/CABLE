"""UnEBOLT with some of a test person's own fMRI: the personal test of CABLE on the same minutes and the same scored part.
python une_personal.py SET SPLIT_NAME SPLIT_JSON WEIGHTS.pt OUT.npz        WEIGHTS: the chosen epoch of that split, written by une_run.py
Own data: the first M minutes of the scan (from volume 12), or the person's other scan. Scored part (chosen later by the scorer): volumes after minute 11 plus 10, or the whole other scan.
Two ways to use them; every setting is saved and the choice is made on the 17 development people, as for CABLE:
  full  all weights trained on, with their optimiser, loss, layer decay and batches, at a constant learning rate; predictions after 5, 10, 20, 40 and 60 steps
  head  the network stays frozen; ridge correction of its output on the 200 features all outputs share, prior mean zero (the same kind of update CABLE uses)"""
import json, os, random, sys, time
sys.path.insert(0, "/data/rivals/UnEBOLT"); os.chdir("/data/rivals/UnEBOLT")
import numpy as np, torch
SET, NAME, SPLIT, CK, OUT = sys.argv[1:6]; TR = 2.0 if SET == "c4" else 2.1; FIRST, GAP, LONG = 12, 10, 11; MINUTES = [3, 5, 8, 11]; RATES = [1e-4, 5e-4]; STEPS = [5, 10, 20, 40, 60]; PENALTY = [10, 100, 1000, 10000, 100000]
BS = 64
if os.environ.get("TRY"): BS, STEPS, RATES, MINUTES = 6, [1, 2], [1e-4], [3]                      # a quick look for errors, never for results
sys.argv = ["main.py", "--nb_roi", "65", "--no_save_ckpt"]
import main as M, utils
from dataset_maker.get_datasets import CyclicSequentialBatchSampler
A = M.get_args(); dev = torch.device("cuda"); chans = utils.get_input_chans(M.VU_CH_NAMES); sp = json.loads(open(SPLIT).read()); torch.backends.cudnn.benchmark = True; t0 = time.time()
W = torch.load(CK, map_location="cpu"); Z = {n: np.load(f"/data/arr/{SET}/{n}.npz") for n in sp["test"]}; SC = {n: (torch.from_numpy(z["eeg"]), z["ev"], z["sel"], torch.from_numpy(z["y65"][z["sel"]])) for n, z in Z.items()}; seven = [int(v) for v in Z[sp["test"][0]]["seven"]]
def win(n, k): x, ev, _, _ = SC[n]; w = x[:, ev[k] - 3200:ev[k] + 1]; return (w - w.mean(1, keepdim=True))[:, :3200]            # k: number of the window; its volume is sel[k]
def batch(n, ks): return (torch.stack([win(n, k) for k in ks]).float().to(dev) / 100).view(len(ks), 26, 16, 200)
def fresh(): m = M.get_models(A); m.load_state_dict(W); return m.to(dev)
@torch.no_grad()
def predict(m, n, ks, feats=False):
    m.eval(); out, F = [], []; h = m.fusion.register_forward_hook(lambda _m, _i, o: F.append(o.detach().cpu())) if feats else None
    for i in range(0, len(ks), 2 * BS): out.append(m(batch(n, ks[i:i + 2 * BS]), input_chans=chans, input_chans_spect=None).cpu())
    if h: h.remove()
    p = torch.cat(out).numpy()[:, seven]; return (p, torch.cat(F).numpy()) if feats else p
def optimiser(m, lr):
    A.lr = lr; n = m.get_num_layers(); a = M.LayerDecayValueAssigner(list(A.layer_decay ** (n + 1 - i) for i in range(n + 2))); o = M.create_optimizer(A, m, skip_list=m.no_weight_decay(), get_num_layer=a.get_layer_id, get_layer_scale=a.get_scale)
    for g in o.param_groups: g["lr"] = lr * g.get("lr_scale", 1.0)
    return o
crit = M.CustomMSECorrLoss(loss_weights={"mse": A.loss_mse_weight, "temporal": A.loss_temporal_weight, "roi": A.loss_roi_weight}); res = {}
def trained(n, known, src, score, tag):
    """known: windows of scan src; score: volumes of scan n to predict"""
    y = SC[src][3]; todo = np.searchsorted(SC[n][2], score)
    for lr in RATES:
        random.seed(12345); torch.manual_seed(12345); m = fresh(); o = optimiser(m, lr); step = 0; bs = min(BS, len(known))
        while step < STEPS[-1]:
            for b in CyclicSequentialBatchSampler(known, bs):
                m.train(True); k = [known[i] for i in b]; loss = crit(m(batch(src, k), input_chans=chans, input_chans_spect=None).float(), y[k].float().to(dev)); o.zero_grad(); loss.backward(); o.step(); step += 1
                if step in STEPS: res[f"{tag}|full|{lr:g}|{step}|{n}"] = predict(m, n, todo).astype(np.float32)
                if step >= STEPS[-1]: break
        del m, o; torch.cuda.empty_cache()
base = fresh(); FE = {n: predict(base, n, np.arange(len(SC[n][2])), True) for n in sp["test"]}; del base; torch.cuda.empty_cache()
def head(n, known, src, score, tag):
    p, f = FE[src]; q, g = FE[n]; y = SC[src][3].numpy()[:, seven]; mu, sd = f[known].mean(0), f[known].std(0) + 1e-6; x = (f[known] - mu) / sd; r = y[known] - p[known]; r0 = r.mean(0); pos = np.searchsorted(SC[n][2], score); xs = (g[pos] - mu) / sd
    for a in PENALTY: res[f"{tag}|head|{a}|0|{n}"] = (q[pos] + r0 + xs @ np.linalg.solve(x.T @ x + a * np.eye(x.shape[1]), x.T @ (r - r0))).astype(np.float32)
for n in sp["test"]:
    vol = SC[n][2]; nv = int(vol[-1]) + 1; part = np.array([v for v in vol if v >= FIRST + int(round(LONG * 60 / TR)) + GAP]); whole = np.array([v for v in vol if v >= FIRST]); res[f"scored|first|{n}"], res[f"scored|other|{n}"] = part, whole
    res[f"pop|first|{n}"], res[f"pop|other|{n}"] = FE[n][0][np.searchsorted(vol, part)], FE[n][0][np.searchsorted(vol, whole)]
    for mi in MINUTES if len(part) >= 60 else []:
        known = [i for i, v in enumerate(vol) if FIRST <= v < FIRST + int(round(mi * 60 / TR))]; head(n, known, n, part, f"first{mi}"); trained(n, known, n, part, f"first{mi}")
    for o in [q for q in sp["test"] if q != n and q.split("-scan")[0] == n.split("-scan")[0]][:1]:
        known = [i for i, v in enumerate(SC[o][2]) if v >= FIRST]; head(n, known, o, whole, "other1"); trained(n, known, o, whole, "other1")
    print(NAME, n, round(time.time() - t0), "s", flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True); np.savez(OUT, **res)
def r(p, y): return float(np.mean([np.corrcoef(p[:, i], y[:, i])[0, 1] for i in range(7)]))
for n in sp["test"]:                                                        # a look at the size only; the choice of setting is made by the scorer on the development people
    Y = Z[n]["y65"][:, seven]; print("RESULT", n, {k: round(r(v, Y[res[f"scored|{'first' if k.startswith(('pop|first', 'first')) else 'other'}|{n}"]]), 3) for k, v in res.items() if k.endswith(n) and not k.startswith("scored")}, flush=True)
