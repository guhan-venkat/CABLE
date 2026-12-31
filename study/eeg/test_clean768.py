"""Tests of clean768.py on a small made-up recording whose EEG is known.   python test_clean768.py   (about 2 minutes, no data needed)
The recording: 32 channels, 5 kHz, 150 volumes of 2.1 s plus two without trigger; EEG = rhythms with changing size; gradient artifact 1000 times larger; heartbeats with two shapes and changing size; helium pump at
multiples of a rate that drifts from 2.3995 to 2.4010 Hz; slow drift; T8 stuck at the amplifier's rail; O1 touching the rail in the strongest gradient peaks. As in the real files the gradients start 13 ms before the trigger and pause for the last 14 ms of a volume."""
import numpy as np, clean768 as c
from scipy.signal import resample_poly
NAMES = c.SCALP[:28] + ["TP9", "TP10", "EOG", "ECG"]; NV = 150
def make(seed=0):
    """Raw samples (n x 32, int16), trigger positions, known EEG at 250 Hz from the first trigger, R times in s."""
    import mne
    g = np.random.default_rng(seed); n = 5000 * 24 + c.TR * (NV + 2); m = n // 20; t = np.arange(m) / 250.; pos0 = 5000 * 8 + 2 * c.TR + 7; P = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]; xyz = np.array([P[k] for k in c.SCALP]) * 10; smooth = lambda f: (lambda v: v / v.std())(c.band(g.normal(size=m + 60000), *f)[30000:-30000])
    x = np.zeros((30, m))
    for lo, hi, a in ((1, 4, 6.), (4, 8, 4.), (8, 13, 5.), (13, 30, 3.)):                                        # 12 sources a band, each with its own slow size changes and its own place
        for _ in range(12): size = np.exp(.7 * smooth((.01, .15))); w = np.exp(-((xyz - xyz[g.integers(30)]) ** 2).sum(1) / g.uniform(.3, 1.)) ; x += np.outer(w, size * smooth((lo, hi))) * a / 2
    x *= np.sqrt(((xyz - np.array(P["FCz"]) * 10) ** 2).sum(1))[:, None] / 1.2                                     # small near the reference
    rr = .95 + .05 * np.sin(np.arange(600) / 9.) + .02 * g.normal(size=600); r = 1.3 + np.cumsum(rr); r = r[r < m / 250 - 1.5]; heart = np.zeros((30, m)); w1 = xyz[:, 0] * 45; w2 = xyz[:, 1] * 25 + 8; ecg = np.zeros(m)
    for q in r:
        i = np.arange(int(q * 250), min(m, int(q * 250) + 230)); u = i / 250. - q; f = lambda d, s, h=0.: np.exp(-(u - d) ** 2 / 2 / s ** 2) * np.cos(2 * np.pi * h * (u - d)); heart[:, i] += (1 + .2 * g.normal()) * np.outer(w1, f(.21, .06, 4.)) + (1 + .3 * g.normal()) * np.outer(w2, f(.33, .08, 3.)); ecg[i] += 900 * f(.0, .008) + 250 * f(.25, .04)
        j = np.arange(max(0, int(q * 250) - 8), int(q * 250)); ecg[j] += 900 * np.exp(-(j / 250. - q) ** 2 / 2 / .008 ** 2)
    turns = np.cumsum(np.linspace(2.3995, 2.4010, m)) / 250.; pump = sum(3. / (k / 5) * np.cos(2 * np.pi * k * turns + g.uniform(0, 6)) * g.uniform(.5, 1.5, 30)[:, None] for k in range(5, 20)); drift = 40 * np.stack([smooth((.01, .2)) for _ in range(30)])
    s = np.arange(c.TR) / 5000.; lobe = np.maximum(0, np.sin(2 * np.pi * s / .06)) ** 3; base = lobe * np.sin(2 * np.pi * 480 * s) + .4 * np.sin(2 * np.pi * s / .06) + .15 * np.sin(2 * np.pi * 33.333 * s + 1); base[-70:] = 0; chg = np.cumsum(g.normal(size=(NV + 2, 2)), 0) * .0001; amp = g.uniform(1500, 5000, 32); X = np.zeros((n, 32), np.int16); full = x + heart + pump + drift
    for k in range(32):
        y = resample_poly(full[k], 20, 1) if k < 30 else np.repeat(ecg if k == 31 else 0 * ecg, 20).astype(float)
        for v in range(NV + 2): a = pos0 + (v - 2) * c.TR - 65; y[a:a + c.TR] += amp[k] * ((1 + chg[v, 0]) * base + chg[v, 1] * np.roll(base, 1)) * (.05 if k == 31 else 1.)
        if NAMES[k] == "O1": y += 16383.5 - np.quantile(y, .998)
        X[:, k] = np.clip(np.round(y / .5), -32767, 32767) if NAMES[k] != "T8" else 32767
    i0 = pos0 % 20; T = resample_poly(np.pad(resample_poly(x, 20, 1, axis=1)[:, i0:], ((0, 0), (0, 20))), 1, 20, axis=1); j = pos0 // 20; pos = pos0 + c.TR * np.arange(NV); return X, pos, T[:, j:j + NV * 525], r - pos0 / 5000.
def logpower(v): return np.log((v[:, :v.shape[1] // 500 * 500].reshape(len(v), -1, 500) ** 2).mean(2) + 1e-6)
def test_whole_chain():
    X, pos, truth, r = make(); Y, ecg, rp, bad, log, full = c.clean(X, NAMES, pos); print({k: v for k, v in log.items() if k not in ("loudness", "to_pred", "corr_pred")}); assert Y.shape == truth.shape == (30, NV * 525)
    assert bad == ["T8"] and log["bad"]["T8"] == "rail"; truth = c.hp(truth); ok = [i for i in range(30) if c.SCALP[i] != "T8"]; out = {}
    for b, (lo, hi) in dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30)).items(): a, e = logpower(c.band(truth, lo, hi, 4)), logpower(c.band(Y, lo, hi, 4)); out[b] = np.array([np.corrcoef(p, q)[0, 1] for p, q in zip(a, e)])
    print("correlation of 2 s log power with the truth, median and lowest channel, rebuilt T8:", {b: (round(float(np.median(v[ok])), 2), round(float(v[ok].min()), 2), round(float(v[12]), 2)) for b, v in out.items()}); assert all(np.median(v[ok]) > .85 for v in out.values())
    e = c.band(Y - truth, 1., 45.)[ok]; v = np.median(np.sqrt((e.reshape(len(ok), NV, 525) ** 2).mean(2)), 0); print("error by volume, uV: first %.1f second %.1f middle %.1f last %.1f" % (v[0], v[1], np.median(v), v[-1])); assert max(v[0], v[1], v[-2], v[-1]) < 2 * np.median(v)
    r = r[(r > 1) & (r < NV * 2.1 - 1)]; d = np.array([(rp - q)[np.argmin(np.abs(rp - q))] for q in r]); print("beats found within 50 ms: %.3f, extra %d, R wave off by %.0f ms" % (np.mean(np.abs(d) < .05), ((rp > 1) & (rp < NV * 2.1 - 1)).sum() - len(r), 1000 * np.median(d))); assert np.mean(np.abs(d) < .05) > .98
def test_edges():
    """Volumes at both ends and without trigger are part of the grid; a clock that is not shared gives fractional starts."""
    p0, P, K = c.clock(1000000 + c.TR * np.arange(50) + np.random.default_rng(0).integers(-1, 2, 50), 1000000 + c.TR * 50 + 50); assert P == c.TR and list(K[:2]) == [-2, -1] and K[-1] == 49
    p0, P, K = c.clock(np.round(1000000 + 10499.92 * np.arange(286)).astype(int), 4100000); assert abs(P - 10499.92) < .01
def test_template_is_linear():
    """The part of a signal that the template takes out is known exactly, so it can be given back."""
    g = np.random.default_rng(0); x, h = g.normal(size=(2, 40 * 525 + 300)); st = np.arange(40) * 525. + 100; assert np.allclose(c.template(x + h, st, 525), c.template(x, st, 525) + c.template(h, st, 525))
def test_no_steps():
    """Beats put back from midpoint to midpoint add up to one everywhere between the first and the last beat."""
    tau = np.arange(-90, 91); ce = 200 + np.cumsum(np.r_[0, np.random.default_rng(0).uniform(95, 135, 30)]); w = c.weave(np.ones((1, 31, 181)), ce, tau, 5000)[0]; i = slice(int(ce[0]), int(ce[-1])); assert np.abs(w[i] - 1).max() < 1e-6
if __name__ == "__main__":
    for f in (test_edges, test_template_is_linear, test_no_steps, test_whole_chain): f(); print(f.__name__, "passed", flush=True)
