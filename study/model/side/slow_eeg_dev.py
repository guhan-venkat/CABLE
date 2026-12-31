"""Exploration, development people only: does the EEG below 1 Hz add to CABLE with the heart?   python slow2.py C1a cable=cable:DIR SLOWDIR"""
import sys; sys.path[:0] = ["/data/code/model19"]
SLOW = sys.argv.pop(); src = open("/data/code/model19/heart_dev.py").read(); exec(compile(src[:src.index("C = M[next(iter(M))]")], "heart_dev", "exec"))
def last(x, n, w, f, fs=10.):
    """f of the last w seconds at the end of every 0.8 s bin; x: channels x samples (10 Hz)"""
    out = []
    for k in range(n): e = min(int(round((k + 1) * .8 * fs)), x.shape[1]); out.append(f(x[:, max(0, e - int(w * fs)):e]))
    return np.array(out)
def rate(z, n):
    """breaths a minute from the upward zero crossings of the strongest component of the breathing band, last three intervals"""
    w, V = np.linalg.eigh(z @ z.T); s = V[:, -1] @ z; up = np.where((s[1:] > 0) & (s[:-1] <= 0))[0] / 10.; iv = np.diff(up); t = up[1:]; ok = (iv > 1.5) & (iv < 10); t, iv = t[ok], iv[ok]; out = np.full(n, 15.)
    for k in range(n):
        q = iv[(t <= (k + 1) * .8) & (t > (k + 1) * .8 - 25)][-3:]
        out[k] = 60 / q.mean() if len(q) else (out[k - 1] if k else 15.)
    return out[:, None]
def feats(r):
    z = np.load(f"{SLOW}/{r['run']}.npz"); n = len(r["valid"]); lsd = lambda y: np.log(y.std(1) + .05); B, L_, M_, E = [z[k].astype(float) for k in ("breath", "slow", "mid", "eog")]
    b = last(B, n, 6, lsd); m = last(M_, n, 6, lsd); e = last(E, n, 5, lsd); s = last(L_, n, .8, lambda y: y.mean(1)); s2 = last(L_, n, 12, lsd)
    return dict(breathamp=b.mean(1, keepdims=True), breathrate=rate(B, n), breathmap=b, midamp=m.mean(1, keepdims=True), midmap=m, eog=e, slowmap=s, slowamp=s2.mean(1, keepdims=True))
FT = [feats(r) for r in runs]; C = M["cable"]; c = r(C); H0 = HR; print(set_, len(runs), "runs", len(U), "people | cable", ci(c), flush=True)
HR = [h[:, :2] for h in H0]; PH = fit((0, 1)); print("heart alone", ci(r(PH)), "| with cable", ci(r(stack(C, PH)) - c), flush=True)
def line(name, *keys):
    global HR; HR = [np.concatenate([f[k] for k in keys], 1) for f in FT]; P = fit(tuple(range(HR[0].shape[1]))); a, t = r(P), r(stack(C, P)); print(f"{name:52s} alone {a.mean():.4f} | with cable {t.mean():.4f}, gain {ci(t - c)}", flush=True)
line("breathing amplitude from the slow EEG", "breathamp"); line("breathing amplitude and rate", "breathamp", "breathrate"); line("breathing amplitude at 26 electrodes", "breathmap"); line("0.45 to 1.2 Hz, amplitude", "midamp"); line("0.45 to 1.2 Hz at 26 electrodes", "midmap"); line("eye channels, 0.15 to 4 Hz", "eog"); line("signed slow voltage at 26 electrodes", "slowmap"); line("amplitude of the slow voltage", "slowamp"); line("all amplitudes", "breathamp", "breathrate", "midamp", "eog", "slowamp")
