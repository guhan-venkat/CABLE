"""SPaRCNet and SIREN on any split: the rival networks of the fair test, and the same networks on CABLE's inputs for the swap test.

One network per run with 7 outputs, the seven fMRI signals at one volume. What goes in is set by --input:
  avg        the 24 s of scalp EEG that end at the trigger of the volume, 26 channels, average reference. This is the default. It makes the input
             independent of the reference a data set was recorded with. --win 3200 gives the published 16 s
  raw        the same with the reference of the recording
  ea         the same window of the aligned EEG (CABLE's causal alignment, b9feat2.euclidean_align)
  m01 (...)  CABLE's feature maps of that member, component scores x 30 lags of 0.8 s, from the files of nets_maps.py.
             The components are those of the split's training people, as in b9lib.build_designs. --sizes cable gives them in CABLE's sizes

  python nets.py --net sparcnet --split splits.json --name 'nb|loso_*' --out OUT        (nets_queue.sh runs both networks)
      one run per matching split and seed, all in one process. Finished runs are skipped, so the same command resumes. It stops if a finished run
      was made with other settings, folders or people.
      OUT/sparcnet_s42/nb_loso_sub01.npz    {test scan: volumes 12 to the end x 7}, the layout of simple.py
      OUT/sparcnet_s42/nb_loso_sub01.json   settings, people trained on and stopped on, checksum of the data, stopping epoch, seconds
      OUT/sparcnet/nb_loso_sub01.npz        mean of the seeds' predictions, written when all seeds are there
      No score of a test person is computed, and test people take no part in any choice.

Data: ARR/SET/SCAN.npz from une_prep.py (eeg 26 x T in microvolts at 200 Hz, ev = trigger samples of the volumes listed in sel, y65, seven). --arr
takes another folder: use a new one for every version of the EEG. --targets replaces the fMRI of c3 and c4: a folder made by jne/fmri/retarget.py
(rest/sub-01-run2.npz, oddball/sub01-scan01.npz), or a pattern such as '/data/x/{place}/cache3/{scan}.npz' (Ynb, volumes x 7).
--split takes splits.json ({"nb|x": {train, val, test}}) or a fold file of folds2.py ({runs, folds}). The word before | is the data set. To train on
some sets and test on another, put the set in front of every scan, as model/cablea.py does: nb:sub01-scan01, rest: (= c3), odd: (= c4), ucl:.
Settings: SETTINGS below, fixed on the 17 development people (nets_tune.py, nets_dev.json). Every one can be changed on the command line.
Different from the published recipes, because it was better on the development people: 24 s of EEG (published 16 s), 100 Hz (200 Hz), division by
the scan's level so far (by 100 uV, or by the window's own 95th percentile), weight decay 2, and the running average of the weights is what is used.
SPaRCNet is imported from the BIOT repository (commit d138e32, MIT). SIREN follows jne/notes/rival_specs.md, section 3c."""
import argparse, copy, fcntl, fnmatch, json, os, sys, time, zlib
if os.environ.pop("LD_LIBRARY_PATH", "") and os.path.isfile(sys.argv[0]): os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])   # the machine's own CUDA files break cuDNN
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1"); os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.signal import butter, sosfilt

BIOT, FIRST, LAGS, SEEDS = "/data/rivals/BIOT/model", 12, 30, (42, 2026, 114514)
SETTINGS = dict(sparcnet=dict(lr=1e-3, wd=2., drop=.5, batch=64, scale="run", sched="const", ema=.998, rate=100, win=4800, rw=0.),
                siren=dict(lr=3e-4, wd=2., drop=.3, batch=64, scale="run", sched="const", ema=.998, rate=100, win=4800, rw=.1))
ON_MAPS = dict(sparcnet=dict(lr=1e-2, wd=.5, drop=0.), siren={})                                                                # what is different on CABLE's maps
EEG, EARLY = ("avg", "raw", "ea"), 4                                                                                               # a trigger may come 4 samples (20 ms) early: the first sample is then repeated
person = lambda scan: scan.split("-scan")[0]


# ------------------------------------------------------------------------------------------------------------------------------ data
def read_splits(path, pattern="*"):
    """{name: {train, val, test}} from splits.json or from a fold file; names start with the set (nb, c3, c4)"""
    d = json.load(open(path))
    if "folds" in d:
        d = {f"{q['name'].split('_')[0]}|{q['name']}": dict(train=[r for r in d["runs"] if r not in q["test"] and r not in q["val"]], val=q["val"], test=q["test"]) for q in d["folds"]}
    d = {k: {p: list(v[p]) for p in ("train", "val", "test")} for k, v in d.items() if any(fnmatch.fnmatchcase(k, q) for q in pattern.split(","))}
    for k, v in d.items():
        who = [{person(n) for n in v[p]} for p in v]
        assert v["train"] and v["val"] and v["test"] and not (who[0] & who[1] or who[0] & who[2] or who[1] & who[2]), f"{k}: a part is empty or a person is in two parts"
    return d


def align(x, sf=200, uv=10.):
    """CABLE's causal alignment (b9feat2.euclidean_align): average reference, then whitening by the mean 1-45 Hz covariance of all
    complete 8 s pieces already past. The result has unit variance; uv brings it back to the usual size of scalp EEG."""
    x = x.astype(np.float64); x = x - x.mean(0); b = sosfilt(butter(4, [1, 45], btype="band", fs=sf, output="sos"), x, axis=1)
    L, C, acc, out = 8 * sf, len(x), 0., np.empty_like(x); W = np.eye(C) / np.sqrt(np.trace(np.cov(b[:, :L])) / C)
    for n, s in enumerate(range(0, x.shape[1], L)):
        out[:, s:s + L] = W @ x[:, s:s + L]
        if s + L <= x.shape[1]:
            acc = acc + np.cov(b[:, s:s + L]); R = acc / (n + 1); w, V = np.linalg.eigh(R + 1e-3 * np.trace(R) / C * np.eye(C)); W = (V / np.sqrt(w)) @ V.T
    return out * uv


def home(name, set_):
    """(folder of the data set, scan) for a scan of a split; a set in front of the name counts more than the set of the split"""
    d, _, scan = name.rpartition(":"); return dict(rest="c3", odd="c4").get(d, d) or set_, scan


def targets(z, set_, name, a):
    """volumes x 7: from the EEG file, or for all sets but nb from --targets. Scan names repeat across the sets, so the place depends on the set"""
    if not a.targets or set_ == "nb": return z["y65"][:, z["seven"]]
    s, r = name[3:].split("-scan"); run = f"sub-{s}-run{int(r)}"; place = dict(c3="rest", c4="oddball").get(set_, set_)
    p = a.targets.format(place=place, scan=name, run=run) if "{" in a.targets else f"{a.targets}/{place}/{run if set_ == 'c3' else name}.npz"
    y = np.load(p)["Ynb"]; assert len(y) == len(z["y65"]), f"{name}: {len(y)} volumes in {p}, {len(z['y65'])} with the EEG"; return y


def running_z(x):
    """b9lib.causal_zs: mean and SD of the scan's own past, current row included"""
    n = torch.arange(1, len(x) + 1, device=x.device, dtype=x.dtype)[:, None]; m = x.cumsum(0) / n; s = ((x ** 2).cumsum(0) / n - m ** 2).clamp_min(0).sqrt(); s[:2] = 1; z = (x - m) / (s + 1e-9); z[:2] = 0; return z


def prior_z(x, lam, n0=1000.):
    """cablea.prior_z: the same, with an SD that starts from the training people's (lam = variance of each component over them)"""
    n = torch.arange(1, len(x) + 1, device=x.device, dtype=x.dtype)[:, None]; m = x.cumsum(0) / n; v = ((x ** 2).cumsum(0) / n - m ** 2).clamp_min(0); z = (x - m) / (((n0 * lam + n * v) / (n0 + n)).sqrt() + 1e-9); z[:2] = 0; return z


class Data:
    """All scans of a set on the GPU, the EEG as running signals: windows are cut there, batch by batch. Arrays run over windows (one per volume)."""
    def __init__(s, set_, scans, a):
        s.a, s.names, s.maps = a, list(scans), a.input not in EEG; X, start, unit, Y, E, s.scan, s.vol, s.nvol, n = [], [], [], [], [], [], [], [], 0
        extra = np.load(a.extra) if a.extra else None; s.t = torch.arange(a.win).cuda(); s.F, s.ok, s.row, s.crc = [], [], [], {}
        for i, name in enumerate(s.names):
            d, scan = home(name, set_); z = np.load(f"{a.arr}/{d}/{scan}.npz"); sel, ev, y = z["sel"], z["ev"], targets(z, d, scan, a); assert np.isfinite(y).all() and len(ev) == len(sel), name
            keep = sel >= FIRST if s.maps else ev >= a.win - EARLY; sel, ev = sel[keep], ev[keep]
            assert np.array_equal(sel[sel >= FIRST], np.arange(FIRST, len(y))), f"{name}: volumes 12 to the end must all have a full window"
            s.crc[name] = zlib.crc32(y.tobytes())
            if s.maps:
                m = np.load(f"{a.maps}/{a.input}/{d}/{scan}.npz"); row = np.round(sel * float(m["tr"]) / .8 - .5).astype(int); s.k = int(m["k"])
                s.F.append(torch.from_numpy(m["X"]).cuda()); s.ok.append(torch.from_numpy(m["valid"]).cuda()); s.row.append(torch.from_numpy(row).cuda()); assert row.max() < len(m["X"]), name; s.crc[name] = zlib.crc32(m["X"].tobytes(), s.crc[name])
            else:
                x = z["eeg"]; assert x.shape[0] == 26 and np.isfinite(x).all() and ev.max() <= x.shape[1], name
                s.crc[name] = zlib.crc32(np.ascontiguousarray(x).tobytes(), s.crc[name])
                x = align(x) if a.input == "ea" else x - x.mean(0) if a.input == "avg" else x
                x = np.pad(np.clip(x, -500, 500).astype(np.float32), ((0, 0), (EARLY, 0)), "edge"); X.append(torch.from_numpy(x)); start.append(n + EARLY + ev - a.win); n += x.shape[1]       # 500 uV: CABLE's own limit for artifacts
            s.scan.append(np.full(len(sel), i)); s.vol.append(sel); s.nvol.append(len(y)); Y.append(y[sel]); E.append(extra[name][sel] if a.extra else np.zeros(len(sel)))
        s.scan, s.vol, s.Y, s.E = map(np.concatenate, (s.scan, s.vol, Y, E)); s.y = torch.from_numpy(s.Y.astype(np.float32)).cuda(); s.good = np.ones(len(s.scan), bool)
        if s.maps: s.ch, s.len, s.good = s.k, LAGS + 2, np.concatenate([ok[r].cpu().numpy() for ok, r in zip(s.ok, s.row)]); return
        s.ch, s.len, s.X, s.start = 26, a.win * a.rate // 200, torch.cat(X, 1).cuda(), torch.from_numpy(np.concatenate(start)).cuda(); s.level()

    def level(s):
        """what a window is divided by. raw: 100 uV. q95: its own 95th percentile, channel by channel (BIOT's scaling). run: 3 x the median of the scan's
        95th percentiles up to this window, channel by channel. run1: the same with one level for all channels"""
        a = s.a; s.unit = torch.full((len(s.scan), 26), 100.).cuda()
        if a.scale == "raw": return
        q = torch.cat([s.cut(b).abs().kthvalue(int(.95 * a.win), -1).values * 100 for b in torch.arange(len(s.scan)).cuda().split(256)]) + 1e-6
        if a.scale == "run1": q = q.mean(1, keepdim=True).expand(-1, 26)
        if a.scale != "q95": q = 3 * torch.cat([torch.stack([w[:j + 1].median(0).values for j in range(len(w))]) for w in q.split(np.bincount(s.scan).tolist())])
        s.unit = q

    def cut(s, b): w = s.X[:, s.start[b][:, None] + s.t].transpose(0, 1); return (w - w.mean(-1, keepdim=True)) / s.unit[b][:, :, None]
    def x(s, b):
        w = s.M[b] if s.maps else s.cut(b)
        return (w if s.maps or s.a.rate == 200 else w.unflatten(-1, (-1, 2)).mean(-1)), (s.e[b] if s.a.extra else None)

    def prepare(s, sp):
        """index of the windows of each part; for the maps also the components of the training people, their running scores and the lags, oldest first"""
        s.part = {p: np.flatnonzero(np.isin(s.scan, [s.names.index(n) for n in sp[p]])) for p in sp}; tr = s.part["train"] = s.part["train"][s.good[s.part["train"]]]
        if s.a.extra: e = s.E[tr]; s.e = torch.from_numpy(((s.E - e.mean()) / (e.std() + 1e-9)).astype(np.float32)).cuda()[:, None]
        if not s.maps: return
        T = torch.cat([s.F[i][s.ok[i]] for i in np.unique(s.scan[tr])]).double(); mu = T.mean(0); lam, V = torch.linalg.eigh((T - mu).T @ (T - mu)); lam, V = lam[-s.k:].flip(0) / len(T), V[:, -s.k:].flip(1); V = V * V.gather(0, V.abs().argmax(0)[None]).sign(); del T
        rel = (lam / lam[0]).sqrt(); cable = getattr(s.a, "sizes", "unit") == "cable"
        lag = torch.arange(LAGS, 0, -1).cuda(); M = []
        for f, row in zip(s.F, s.row): R = (f.double() - mu) @ V; Z = (prior_z(R, lam) if cable else running_z(R)).clamp(-3, 3) * (rel / (rel ** 2).mean().sqrt() if cable else 1); at = row[:, None] - lag; M.append((Z[at.clamp_min(0)] * (at >= 0)[:, :, None]).transpose(1, 2).float())
        s.M = F.pad(torch.cat(M), (2, 0)) * .2                                                                                # two empty steps make 32; .2 = the usual size of EEG / 100 uV

    def batches(s, a, rng):
        """SPaRCNet: shuffled windows. SIREN: 16 volumes of one scan stay together, so that its loss can take r inside a scan"""
        g = group(a); tr = s.part["train"]; c = [rng.permutation(w)[:len(w) // g * g].reshape(-1, g) for w in ([tr] if g == 1 else [tr[s.scan[tr] == i] for i in np.unique(s.scan[tr])])]
        c = np.concatenate(c); c = c[rng.permutation(len(c))]; m = a.batch // g; return [torch.from_numpy(c[j:j + m].ravel()).cuda() for j in range(0, len(c) - m + 1, m)]


# -------------------------------------------------------------------------------------------------------------------------- networks
class Sine(nn.Module):
    """sin(Wx + b), started as the SIREN authors do with w0 = 30. They write sin(30 (W'x + b')) and train W', which makes every step of the
    optimiser 30 times larger; at the learning rates used here that version does not learn (validation r below .1), so W itself is trained."""
    def __init__(s, i, o, first): super().__init__(); s.f = nn.Linear(i, o); c = 30 / i if first else (6 / i) ** .5; nn.init.uniform_(s.f.weight, -c, c); s.f.bias.data.mul_(30)
    def forward(s, x): return torch.sin(s.f(x))


class Siren(nn.Module):
    """Two sine layers across channels at every time sample, then 4 wav2vec-like blocks. The linear layer sees every remaining time step (12 for
    raw EEG), so it can weight recent and old EEG differently; with their average instead, development r was lower (.19 against .28, one fold)."""
    def __init__(s, ch, length, drop, k=1.):
        z = lambda n: int(round(n * k)); super().__init__(); s.front = nn.Sequential(Sine(ch, z(256), True), Sine(z(256), z(256), False), nn.Linear(z(256), z(64))); w, p = [z(n) for n in (64, 64, 128, 256, 256)], 4 if length > 1000 else 2; s.out = z(256) * (length // p ** 4)
        s.conv = nn.Sequential(*[m for i, o in zip(w, w[1:]) for m in (nn.Conv1d(i, o, 3, padding=1), nn.GroupNorm(1, o), nn.GELU(), nn.Dropout(drop), nn.MaxPool1d(p))])
    def forward(s, x):
        with torch.autocast("cuda", enabled=False): h = s.front(x.float().transpose(1, 2)).transpose(1, 2)                     # the sine needs full precision
        return s.conv(h).flatten(1)


class Net(nn.Module):
    """Body, then one linear layer to the 7 signals. With an extra scalar e per volume the layer sees [h, e h, e], so every weight can change with e"""
    def __init__(s, a, ch, length):
        super().__init__()
        if a.net == "sparcnet":
            if BIOT not in sys.path: sys.path.insert(0, BIOT)
            from sparcnet import SPaRCNet
            m = SPaRCNet(in_channels=ch, sample_length=length, n_classes=7, drop_rate=a.drop); s.body, k = nn.Sequential(m.encoder, nn.Flatten(), nn.ELU()), m.classifier[1].in_features
        else: s.body = Siren(ch, length, a.drop, getattr(a, 'width', 1.)); k = s.body.out
        s.head = nn.Linear(2 * k + 1 if a.extra else k, 7); nn.init.zeros_(s.head.bias); s.head.weight.data.mul_(.1)             # small first outputs
    def forward(s, x, e=None):
        with torch.autocast("cuda", torch.bfloat16): h = s.body(x)
        h = h.float(); return s.head(h if e is None else torch.cat([h, e * h, e], 1))


def group(a): return 16 if a.net == "siren" else 1
def loss_of(p, y, g, rw):
    """squared error; SIREN adds rw x (1 - r), r inside each scan's 16 volumes"""
    mse = F.mse_loss(p, y)
    if g == 1 or not rw: return mse
    p, y = (v.view(-1, g, 7) - v.view(-1, g, 7).mean(1, keepdim=True) for v in (p, y)); return mse + rw * (1 - ((p * y).sum(1) / (p.norm(dim=1) * y.norm(dim=1) + 1e-6)).mean())


# ------------------------------------------------------------------------------------------------------------- training and scoring
@torch.no_grad()
def predict(net, D, idx): net.eval(); return torch.cat([net(*D.x(b)) for b in torch.from_numpy(idx).cuda().split(512 if getattr(D.a, 'width', 1.) <= 1 else 64)]).cpu().numpy()


def score(p, D, idx):
    """{person: r}: volumes 12 onward, r per scan and signal, mean over the 7 signals, then over the person's scans"""
    out = {}; sc, ok = D.scan[idx], D.vol[idx] >= FIRST
    for i in np.unique(sc):
        u, v = (w[(sc == i) & ok].astype(np.float64) for w in (p, D.Y[idx])); u, v = u - u.mean(0), v - v.mean(0)
        out.setdefault(person(D.names[i]), []).append(((u * v).sum(0) / np.sqrt((u ** 2).sum(0) * (v ** 2).sum(0) + 1e-12)).mean())
    return {k: float(np.mean(v)) for k, v in out.items()}
mean = lambda d: float(np.mean(list(d.values())))


class Trainer:
    """One network, compiled once and started again from a new seed for every run (compiling halves the time of a step, same arithmetic)."""
    def __init__(s, a, ch, length, fast=True):
        torch.set_float32_matmul_precision("high"); torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True      # so that a seed gives the same network every time
        s.shape, s.g = (ch, length), group(a); s.net = Net(a, ch, length).cuda(); s.avg = copy.deepcopy(s.net)
        s.net.train(); f = lambda x, y, e: loss_of(s.net(x, e), y, s.g, a.rw); s.loss = torch.compile(f, mode="reduce-overhead") if fast else f; s.fast, s.ready = fast, False

    def warm(s, D, a):
        """compile now, with four steps that are thrown away: fit starts from new weights, and every run then goes through the same compiled steps"""
        s.net.train()
        for b in D.batches(a, np.random.default_rng(0))[:4]:
            if s.fast: torch.compiler.cudagraph_mark_step_begin()
            x, e = D.x(b); s.loss(x, D.y[b], e).backward(); s.net.zero_grad(set_to_none=True)
        s.ready = True

    def fit(s, D, a, seed, log=None, each=None):
        """Train on D.part["train"]; keep the weights of the epoch with the best mean r on the validation people; stop after `patience` epochs without a better
        one. a.ema > 0: the weights judged and kept are a running average over steps. each(epoch, net, avg), for tuning: called after every epoch,
        returns the validation r of the weights and of their average; training goes on until both have stopped improving."""
        if not s.ready: s.warm(D, a)
        torch.manual_seed(seed); rng = np.random.default_rng(seed); net, avg = s.net, s.avg; net.load_state_dict(Net(a, *s.shape).state_dict()); avg.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, fused=True); P, Q = ([v for v in m.state_dict().values() if v.is_floating_point()] for m in (net, avg))
        best, top, keep, late, high, hist, n, t0, val = -1, -9., None, -1, -9., [], 0, time.time(), D.part["val"]
        for ep in range(a.epochs):
            net.train(); tot = 0.; B = D.batches(a, rng)
            for b in B:
                if a.sched == "cos":                                                                                         # 1/6 of the epochs to warm up, then a cosine down to 1e-6
                    u, w = n / (len(B) * a.epochs), 1 / 6; opt.param_groups[0]["lr"] = a.lr * u / w if u < w else 1e-6 + (a.lr - 1e-6) * .5 * (1 + np.cos(np.pi * (u - w) / (1 - w)))
                if s.fast: torch.compiler.cudagraph_mark_step_begin()
                x, e = D.x(b); loss = s.loss(x, D.y[b], e); loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); tot = tot + loss.detach(); n += 1
                if a.ema or each: torch._foreach_lerp_(Q, P, 1 - min(a.ema or .998, n / (n + 10)))
            m = avg if a.ema else net; r, r2 = each(ep, net, avg) if each else (mean(score(predict(m, D, val), D, val)), -9.); hist.append((float(tot) / len(B), r))
            if r2 > high: late, high = ep, r2
            if log: log(f"  epoch {ep:3d} loss {hist[-1][0]:.4f}  {time.time() - t0:.0f} s")
            if r > top: best, top, keep = ep, r, copy.deepcopy(m.state_dict())
            elif ep - max(best, late) >= a.patience: break
        avg.load_state_dict(keep); return avg, best, hist, time.time() - t0


# ---------------------------------------------------------------------------------------------------------------------------- queue
def write(path, arrays, info):
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(info, open(path[:-4] + ".json", "w")); tmp = f"{path}.{os.getpid()}.tmp.npz"; np.savez(tmp, **arrays); os.replace(tmp, path)


class gpu:
    """with gpu(): one training at a time on this machine (two side by side take a quarter longer in all). NOLOCK=1 turns it off, for the small runs on maps"""
    def __enter__(s): s.f = open("/tmp/nets_gpu.lock", "w"); os.environ.get("NOLOCK") or fcntl.flock(s.f, fcntl.LOCK_EX)
    def __exit__(s, *e): s.f.close()


def queue(a):
    S = read_splits(a.split, a.name); assert S, f"no split matches {a.name}"; seeds = [int(v) for v in a.seeds.split(",")]; tag = a.tag or a.net + ("" if a.input == "avg" else f"_{a.input}") + ("_x" if a.extra else "")
    file = lambda k, seed=None: f"{a.out}/{tag}{'' if seed is None else f'_s{seed}'}/{k.replace('|', '_')}.npz"; mine = {q: v for q, v in vars(a).items() if q not in ("split", "name", "seeds", "log", "out", "tag")}; todo = []
    for seed, k in [(seed, k) for seed in seeds for k in S]:
        if not os.path.exists(file(k, seed)): todo.append((seed, k)); continue
        j = json.load(open(file(k, seed)[:-4] + ".json")); bad = {q: (j["settings"].get(q), v) for q, v in mine.items() if j["settings"].get(q) != v}                      # never mix old and new
        if bad or j["fitted_on"] != S[k]["train"] or j["stopped_on"] != S[k]["val"]: raise SystemExit(f"{file(k, seed)} was made with other settings, folders or people: {bad or 'people'}. Use another --out or --tag")
    print(f"{tag}: {len(S)} splits x {len(seeds)} seeds, {len(todo)} runs to do", flush=True); D, T, now, spent = None, None, None, []; os.makedirs(f"{a.out}/.locks", exist_ok=True)
    for j, (seed, k) in enumerate(todo):
        lock = open(f"{a.out}/.locks/{tag}_s{seed}_{k.replace('|', '_')}", "w")
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)                                                                # another process on this machine has this run
        except BlockingIOError: continue
        if os.path.exists(file(k, seed)): continue
        t, set_, sp = time.time(), k.split("|")[0], S[k]
        if set_ != now: D = None; torch.cuda.empty_cache(); D, now = Data(set_, sorted({n for q in S if q.split("|")[0] == set_ for p in S[q].values() for n in p}), a), set_; T = T or Trainer(a, D.ch, D.len); print(f"  {set_}: {len(D.names)} scans loaded in {time.time() - t:.0f} s", flush=True)
        D.prepare(sp); T.ready or T.warm(D, a); idx, out = D.part["test"], {}
        with gpu(): t = time.time(); net, best, hist, sec = T.fit(D, a, seed, log=print if a.log else None); p = predict(net, D, idx)
        for i in np.unique(D.scan[idx]): w = (D.scan[idx] == i) & (D.vol[idx] >= FIRST); out[D.names[i]] = p[w].astype(np.float32); assert len(out[D.names[i]]) == D.nvol[i] - FIRST and np.isfinite(out[D.names[i]]).all()
        assert sorted(out) == sorted(sp["test"])
        write(file(k, seed), out, dict(split=k, model=tag, seed=seed, best_epoch=best, epochs_run=len(hist), seconds=round(sec), fitted_on=sp["train"], stopped_on=sp["val"], windows=len(D.part["train"]), data=f"{zlib.crc32(repr([(n, D.crc[n]) for p in sp.values() for n in p]).encode()):08x}",
                                       settings=mine, val_r=[round(h[1], 4) for h in hist], train_loss=[round(h[0], 4) for h in hist]))
        spent.append(time.time() - t); print(f"  {k} seed {seed}: stopped at epoch {best} of {len(hist)}, {spent[-1]:.0f} s; {len(todo) - j - 1} left, about {np.mean(spent) * (len(todo) - j - 1) / 3600:.1f} h", flush=True)
        average(a, file, k, seeds, tag, sp)
    for k in S: average(a, file, k, seeds, tag, S[k])
    print(f"QUEUE_DONE {tag}", flush=True)


def average(a, file, k, seeds, tag, sp):
    """mean of the seeds' predictions, as soon as all seeds are there; made again if the seeds or their files have changed"""
    new, f = file(k), [file(k, v) for v in seeds]
    if len(seeds) < 2 or not all(map(os.path.exists, f)): return
    if os.path.exists(new) and json.load(open(new[:-4] + ".json"))["mean_of_seeds"] == seeds and max(map(os.path.getmtime, f)) <= os.path.getmtime(new): return
    Z, J = [np.load(p) for p in f], [json.load(open(p[:-4] + ".json")) for p in f]; assert len({j["data"] for j in J}) == 1, f"{k}: the seeds saw different data"
    write(new, {n: np.mean([z[n] for z in Z], 0) for n in Z[0].files}, dict(split=k, model=tag, mean_of_seeds=seeds, fitted_on=sp["train"], stopped_on=sp["val"], data=J[0]["data"], settings=J[0]["settings"]))


def options(argv=None):
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); add = q.add_argument
    add("--net", choices=list(SETTINGS), required=True); add("--split"); add("--name", default="*", help="patterns for split names, with commas between them"); add("--out"); add("--seeds", default=",".join(map(str, SEEDS))); add("--tag", default="", help="name of the output folder")
    add("--input", default="avg", help="avg, raw, ea or a CABLE member such as m01"); add("--arr", default="/data/arr"); add("--targets", default=""); add("--maps", default="/data/maps"); add("--extra", default="", help="npz: scan name -> one number per volume")
    add("--lr", type=float); add("--wd", type=float); add("--drop", type=float); add("--batch", type=int); add("--scale", choices=("raw", "run", "run1", "q95")); add("--sched", choices=("const", "cos")); add("--ema", type=float); add("--rate", type=int, choices=(200, 100)); add("--win", type=int, help="EEG samples at 200 Hz before a volume: 4800 = 24 s, as CABLE's lags; 3200 = 16 s, as published"); add("--rw", type=float)
    add("--sizes", choices=("unit", "cable"), default="unit", help="size of the components of CABLE's maps. unit: all the same, by the scan's own running SD. cable: the very numbers of CABLE's linear model, each component in proportion to its SD over the training people")
    add("--width", type=float, default=1., help="SIREN: every hidden layer times this"); add("--epochs", type=int, default=100); add("--patience", type=int, default=5); add("--log", action="store_true"); a = q.parse_args(argv)
    for k, v in dict(SETTINGS[a.net], **({} if a.input in EEG else ON_MAPS[a.net])).items():
        if getattr(a, k) is None: setattr(a, k, v)
    if a.sizes == "unit": del a.sizes                                                                                         # so that runs made before this option still count as the same setting
    if a.width == 1.: del a.width
    return a


if __name__ == "__main__": queue(options())
