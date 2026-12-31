"""The extractor against the forward pass of the repository, and its speed."""
import time, torch, numpy as np, labram_feats as L
torch.set_num_threads(8); m, ch = L.model(); print(ch); x = torch.randn(32, 26, 4, 200) * .2
with torch.no_grad():
    t = time.time(); o = L.tokens(m, ch, x, [4, 8, 12]); print({k: (tuple(v.shape), round(float(v.std()), 3)) for k, v in o.items()}, round(time.time() - t, 2), "s for 32 windows of 4 s")
    t = time.time(); L.tokens(m, ch, torch.randn(32, 26, 8, 200) * .2, [4, 8, 12]); print(round(time.time() - t, 2), "s for 32 windows of 8 s")
    full = m.forward_ts_features(x, input_chans=ch, return_all_tokens=True); print("largest difference from the pass of the repository", float((full[:, 1:].reshape(32, 26, 4, 200).mean(2) - o[12]).abs().max()))
