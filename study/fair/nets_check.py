"""Checks of nets.py with known answers, on the 17 development people only.

  python nets_check.py NET OUT.json [check ...]      without names: all checks. Settings are those of nets.SETTINGS, or options of nets.py in MORE="..."

  same      the compiled training step against the plain one: loss of 30 steps from the same start (no dropout)
  overfit   one batch of 64 windows learned by heart: share of the target variance explained
  known     a target made from the EEG (alpha power over the back of the head, 4 to 9 s ago, plus noise that caps r at a known value),
            learned on training people and scored on people the network has never seen
  real      the true targets: r on unseen people; squared error against the best constant; the same network fed with windows from
            another time of the scan, from another person, and with phase-scrambled EEG
  broken    training targets taken from another scan: r on unseen people must be about 0
  repeat    the same seed twice"""
import json, sys, time
from nets import *
from nets_tune import dev_scans, dev_fold


def no_dropout(net):
    for m in net.modules():
        if isinstance(m, nn.Dropout): m.p = 0.
        if hasattr(m, "drop_rate"): m.drop_rate = 0.
    return net


def compiled_same(a, D, T, log):
    """30 steps from one start, on the same batches; dropout off because the two versions draw their random numbers differently"""
    out, pred = [], []
    for fast in (False, True):
        t = Trainer(a, D.ch, D.len, fast); no_dropout(t.net); torch.manual_seed(1); t.net.load_state_dict(Net(a, D.ch, D.len).state_dict())
        opt = torch.optim.AdamW(t.net.parameters(), lr=a.lr, weight_decay=a.wd, fused=True); B = D.batches(a, np.random.default_rng(1))[:30]; L = []
        for b in B:
            if fast: torch.compiler.cudagraph_mark_step_begin()
            x, e = D.x(b); loss = t.loss(x, D.y[b], e); loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); L.append(float(loss))
        out.append(np.array(L)); pred.append(predict(t.net, D, D.part["val"])); del t; torch.cuda.empty_cache()
    log(same_loss_difference_first_step=float(abs(out[0][0] - out[1][0])), same_loss_largest_difference_30_steps=float(np.abs(out[0] - out[1]).max()), same_loss_first_and_last=[float(out[0][0]), float(out[0][-1])],
        same_r_between_the_two_versions_predictions=float(np.corrcoef(pred[0].ravel(), pred[1].ravel())[0, 1]), same_sd_of_predictions=[float(p.std()) for p in pred])


def overfit(a, D, T, log):
    """no weight decay, no dropout: the network must be able to learn 64 windows by heart"""
    torch.manual_seed(1); net = no_dropout(Net(a, D.ch, D.len)).cuda().train(); b = D.batches(a, np.random.default_rng(3))[0][:64]; opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0., fused=True)
    x, e = D.x(b); y = D.y[b]; v = float((y - y.mean(0)).pow(2).mean()); trace = []
    for i in range(400):
        loss = F.mse_loss(net(x, e), y); loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        if i in (0, 24, 99, 199, 399): trace.append(round(1 - float(loss) / v, 4))
    log(overfit_explained_after_1_25_100_200_400_steps=trace)


def known_target(D, a, cap=.6):
    """alpha power over the back of the head, averaged from 9 to 4 s before the volume, z-scored per scan, plus white noise so that a perfect
    model reaches r = cap. Made from the recorded signal with scipy, without the window code of nets.py. One row per window of D, in the same order."""
    from scipy.signal import hilbert, sosfiltfilt
    rng = np.random.default_rng(0); Y = []
    for i, name in enumerate(D.names):
        z = np.load(f"{a.arr}/nb/{name}.npz"); x = z["eeg"].astype(np.float64); ev = z["ev"][np.isin(z["sel"], D.vol[D.scan == i])]; x = x - x.mean(0)
        sos = butter(4, [8, 13], btype="band", fs=200, output="sos"); p = np.log(np.abs(hilbert(sosfiltfilt(sos, x, axis=1), axis=1)) ** 2 + 1e-3)
        power = p.mean(1); back = np.argsort(-power)[:6]; c = np.r_[0., np.cumsum(p[back].mean(0))]                        # the six channels with the most alpha
        s = (c[ev - 800] - c[ev - 1800]) / 1000; s = (s - s.mean()) / s.std(); Y.append(np.stack([cap * s + (1 - cap ** 2) ** .5 * rng.standard_normal(len(s)) for _ in range(7)], 1))
    Y = np.concatenate(Y); assert len(Y) == len(D.Y); return Y


def with_targets(D, Y):
    old = D.Y, D.y; D.Y = Y; D.y = torch.from_numpy(Y.astype(np.float32)).cuda(); return old


def known(a, D, T, log):
    old = with_targets(D, known_target(D, a)); r = {}
    for k in (0, 1):
        D.prepare(dev_fold(k, D.names)); net, best, hist, sec = T.fit(D, a, 42); r.update(score(predict(net, D, D.part["test"]), D, D.part["test"])); print("  validation r by epoch", [round(h[1], 2) for h in hist], flush=True)
    D.Y, D.y = old; log(known_target_ceiling=.6, known_target_r_unseen_people=round(mean(r), 4), known_target_per_person={k: round(v, 3) for k, v in r.items()})


def real(a, D, T, log):
    """folds 0 to 2: nine unseen people"""
    R = {k: {} for k in ("true", "other_time", "other_person", "phase_scrambled")}; E, C, S = [], [], []
    for k in (0, 1, 2):
        sp = dev_fold(k, D.names); D.prepare(sp); net, best, hist, sec = T.fit(D, a, 42); idx = D.part["test"]; p = predict(net, D, idx); R["true"].update(score(p, D, idx)); y = D.Y[idx]
        E.append(((p - y) ** 2).mean()); C.append(((y - D.Y[D.part["train"]].mean(0)) ** 2).mean())
        q = p.copy()
        for i in np.unique(D.scan[idx]): w = np.flatnonzero(D.scan[idx] == i); q[w] = p[np.roll(w, len(w) // 2)]                # windows from half a scan away
        R["other_time"].update(score(q, D, idx)); names = list(np.unique(D.scan[idx])); q = p.copy()
        for i in names:
            j = next(v for v in names if person(D.names[v]) != person(D.names[i])); q[D.scan[idx] == i] = p[D.scan[idx] == j]
        R["other_person"].update(score(q, D, idx))
        if not D.maps:                                                                                                          # same spectrum in every channel, random phases, relations between channels kept
            X = D.X.clone(); g = torch.Generator().manual_seed(k); ends = np.r_[0, np.cumsum([np.load(f"{a.arr}/nb/{n}.npz")["eeg"].shape[1] + EARLY for n in D.names])]; assert ends[-1] == D.X.shape[1]
            for i in names: f = torch.fft.rfft(D.X[:, ends[i]:ends[i + 1]]); u = torch.rand(f.shape[1], generator=g).cuda() * 2 * np.pi; D.X[:, ends[i]:ends[i + 1]] = torch.fft.irfft(f * torch.exp(1j * u), n=int(ends[i + 1] - ends[i]))
            unit = D.unit; D.level(); R["phase_scrambled"].update(score(predict(net, D, idx), D, idx)); D.X, D.unit = X, unit              # the scale, too, comes from the scrambled signal
    log(real_r_unseen_people={k: round(mean(v), 4) for k, v in R.items() if v}, real_se={k: round(float(np.std(list(v.values()), ddof=1) / len(v) ** .5), 4) for k, v in R.items() if v}, squared_error=round(float(np.mean(E)), 4), squared_error_constant=round(float(np.mean(C)), 4), real_per_person={k: round(v, 3) for k, v in R["true"].items()})


def broken(a, D, T, log):
    r = {}; Y = D.Y.copy(); n = len(D.names)
    for i in range(n):                                                                                                          # every scan gets the targets of the next person's scan
        j = next((i + d) % n for d in range(1, n) if person(D.names[(i + d) % n]) != person(D.names[i])); Y[D.scan == i] = D.Y[D.scan == j]
    true = D.Y
    for k in (0, 1, 2):
        with_targets(D, Y); D.prepare(dev_fold(k, D.names)); net, best, hist, sec = T.fit(D, a, 42); with_targets(D, true); r.update(score(predict(net, D, D.part["test"]), D, D.part["test"]))
    log(broken_pairing_r_unseen_people=round(mean(r), 4), broken_pairing_se=round(float(np.std(list(r.values()), ddof=1) / len(r) ** .5), 4))


def repeat(a, D, T, log):
    D.prepare(dev_fold(0, D.names)); P = []
    for _ in range(2): net, best, hist, sec = T.fit(D, a, 42); P.append((predict(net, D, D.part["test"]), best, hist))
    log(repeat_largest_difference=float(np.abs(P[0][0] - P[1][0]).max()), repeat_best_epochs=[P[0][1], P[1][1]], repeat_first_loss=[P[0][2][0][0], P[1][2][0][0]], repeat_r=[round(mean(score(p[0], D, D.part["test"])), 4) for p in P])


if __name__ == "__main__":
    a = options(["--net", sys.argv[1]] + os.environ.get("MORE", "").split()); out = sys.argv[2]; res = json.load(open(out)) if os.path.exists(out) else {}
    def log(**k): res.update(k); json.dump(res, open(out, "w"), indent=1); print(json.dumps(k), flush=True)
    D = Data("nb", dev_scans(a.arr), a); D.prepare(dev_fold(0, D.names)); print(len(D.names), "scans", vars(a), flush=True); T = None
    checks = dict(same=compiled_same, overfit=overfit, known=known, real=real, broken=broken, repeat=repeat)
    for c in sys.argv[3:] or checks:
        if c not in ("same", "overfit") and T is None: T = Trainer(a, D.ch, D.len)
        t = time.time(); checks[c](a, D, T, log); print(f"  {c}: {time.time() - t:.0f} s", flush=True)
    print("CHECK_DONE", flush=True)
