"""Features of a pretrained EEG network that is not trained any further (Part S1): LaBraM-base, the weights UnEBOLT starts from.

    python labram_feats.py SET PROCS WINDOWS LAYERS       e.g. nb 16 4,8 4,8,12     writes WORK/labram/{set}/{run}__w{seconds}_l{layer}.npy, 0.8 s bins x (26 channels x 200 numbers)
Window of EEG that ends at the end of every 0.8 s bin, one patch per second; the 200 numbers of every channel are averaged over the patches of the window. Input as UnEBOLT gets it: recording's own reference, high-pass 0.5 Hz
(here forward only), 200 Hz, mean of the window removed, divided by 100 microvolts. Layer 12 is taken after the network's last normalization. The network's code comes from UnEBOLT's repository (UNEREPO).
`tokens` follows forward_features of LaBraM (github.com/935963004/LaBraM, modeling_finetune.py; MIT, notice in THIRD_PARTY.md)."""
import os, sys; from pathlib import Path
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from eegs import WORK, eeg, feats, stems, COMMON
from scipy.signal import butter, resample_poly, sosfilt
CK = os.environ.get("LABRAM", "/home/ubuntu/labram/labram-base.npz")      # weights of the encoder (names without "student."), taken out of labram-base.pth with torch.load(weights_only=True)
def model():
    """the spatio-temporal encoder of UnEBOLT with LaBraM's released weights. Three training helpers of the package timm are replaced by their one-line meaning, so that the repository's file loads without it"""
    import ast, re, torch, types
    mod = lambda n, **k: sys.modules.setdefault(n, types.ModuleType(n)).__dict__.update(k); idt = lambda f: f; mod("timm"); mod("timm.models"); mod("timm.models.layers", drop_path=lambda x, *a, **k: x, trunc_normal_=lambda t, **k: t); mod("timm.models.registry", register_model=idt); mod("linear_attention_transformer", LinearAttentionTransformer=lambda **k: torch.nn.Identity())
    repo = os.environ.get("UNEREPO", "/sleep/unerepo"); sys.path[:0] = [repo]; from functools import partial; from models.unebolt_model import UnEBOLT
    m = UnEBOLT(patch_size=200, embed_dim=200, depth=12, num_heads=10, mlp_ratio=4, qk_norm=partial(torch.nn.LayerNorm, eps=1e-6), norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), init_values=.1, use_mean_pooling=False)
    z = np.load(CK); r = m.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=False); used = ("patch_embed", "blocks", "pos_embed", "time_embed", "cls_token", "norm"); lost = [k for k in r.missing_keys if k.startswith(used)]; odd = [k for k in r.unexpected_keys if k.startswith(used)]; assert not lost and not odd, (lost, odd)
    names = ast.literal_eval(re.search(r"standard_1020\s*=\s*(\[.*?\])", Path(repo, "utils.py").read_text(), re.S).group(1)); return m.eval(), [0] + [names.index(c.upper()) + 1 for c in COMMON]
def tokens(m, ch, x, layers):
    """x: windows x 26 x seconds x 200 -> {layer: windows x 26 x 200}"""
    import torch
    n, c, a, _ = x.shape; h = torch.cat((m.cls_token.expand(n, -1, -1), m.patch_embed(x)), 1); pe = m.pos_embed[:, ch]; h = h + torch.cat((pe[:, :1].expand(n, -1, -1), pe[:, 1:].unsqueeze(2).expand(n, -1, a, -1).flatten(1, 2)), 1); h[:, 1:] += m.time_embed[:, :a].unsqueeze(1).expand(n, c, -1, -1).flatten(1, 2); out = {}
    for i, b in enumerate(m.blocks, 1):
        h = b(h, rel_pos_bias=None)
        if i in layers: q = m.norm(h) if i == len(m.blocks) else h; out[i] = q[:, 1:].reshape(n, c, a, -1).mean(2)
    return out
def one(a):
    import torch
    set_, n, ws, ls = a; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2"))); d = WORK / "labram" / set_; d.mkdir(parents=True, exist_ok=True)
    if all((d / f"{n}__w{w}_l{l}.npy").exists() for w in ws for l in ls): return n, "there"
    m, ch = model(); nb = len(feats(set_, n)["cf2"]); x, sf = eeg(set_, n); x = sosfilt(butter(2, .5, btype="high", fs=sf, output="sos"), x, axis=1); x = resample_poly(x, 200, int(sf), axis=1) if sf != 200 else x; ends = np.round((np.arange(nb) + 1) * .8 * 200).astype(int)
    with torch.no_grad():
        for w in ws:
            ok = [k for k, e in enumerate(ends) if e - 200 * w >= 0 and e <= x.shape[1]]; o = {l: np.full((nb, 26 * 200), np.nan, np.float32) for l in ls}
            for q in np.array_split(ok, max(1, len(ok) // 64)):
                s = np.stack([x[:, ends[k] - 200 * w:ends[k]] for k in q]); s = (s - s.mean(2, keepdims=True)) / 100
                for l, v in tokens(m, ch, torch.from_numpy(s.astype(np.float32)).reshape(len(q), 26, w, 200), ls).items(): o[l][q] = v.reshape(len(q), -1).numpy()
            for l in ls: np.save(d / f"{n}__w{w}_l{l}.tmp.npy", o[l]); os.replace(d / f"{n}__w{w}_l{l}.tmp.npy", d / f"{n}__w{w}_l{l}.npy")
    return n, nb, {l: round(float(np.nanstd(o[l])), 3) for l in ls}
if __name__ == "__main__":
    import multiprocessing as mp
    set_, procs = sys.argv[1], int(sys.argv[2]); ws, ls = [[int(q) for q in sys.argv[i].split(",")] for i in (3, 4)]
    with mp.get_context("spawn").Pool(procs) as pool:
        for r in pool.imap_unordered(one, [(set_, n, ws, ls) for n in stems(set_)]): print(*r, flush=True)
    print("LABRAM_DONE", set_)
