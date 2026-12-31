"""Tests of clean116.py on a small made-up recording whose EEG is known.   python test_clean116.py   (about 1 minute, no data needed)
The recording: 43 electrode pairs at 250 Hz, 170 volumes of 2 s; EEG = rhythms with changing size at 34 electrodes and two mastoids; heartbeats with two shapes and changing size, plus voltages induced in single pairs, so that
they do not add up to zero around a loop; the heart beats at 105 a minute in the first minute and at 65 later; what the authors' template leaves of the gradients, changing slowly over the volumes; pump lines; drift;
one pair full of noise (T8-C4, left out in person 12, whose matrix is used here); two heart leads, one of them weak."""
import numpy as np, clean116 as c, clean768 as c7
def make(seed=0, noisy="T8-C4"):
    g = np.random.default_rng(seed); n = c.NVOL * c.TR; t = np.arange(n) / 250.; xyz = c.positions(c.N) * 10; smooth = lambda *f: (lambda v: v / v.std())(c.band(g.normal(size=n + 60000), *f)[30000:-30000]); x = np.zeros((36, n))
    for lo, hi, a in ((1, 4, 7.), (4, 8, 5.), (8, 13, 6.), (13, 30, 4.)):                                                # 12 sources a band, each with its own slow size changes and its own place
        for _ in range(12): size = np.exp(.7 * smooth(.01, .15)); w = np.exp(-((xyz - xyz[g.integers(36)]) ** 2).sum(1) / g.uniform(.3, 1.)); x += np.outer(w, size * smooth(lo, hi)) * a
    rr = np.r_[np.full(105, .57), np.full(330, .92)] + .012 * g.normal(size=435) + .02 * np.sin(np.arange(435) / 7.); r = .4 + np.cumsum(rr); r = r[r < n / 250 - .1]; art = np.zeros((43, n)); ld = 3 * np.stack([smooth(1, 30), smooth(1, 30)])
    w1, w2 = c.B @ (xyz[:, 0] * 45), c.B @ (xyz[:, 1] * 25); w3 = 6 * g.normal(size=43)
    for q in np.r_[r[0] - .57, r, r[-1] + .92]:
        i = np.arange(max(0, int(q * 250) - 20), min(n, int(q * 250) + 230)); u = i / 250. - q; f = lambda d, s, h=0.: np.exp(-(u - d) ** 2 / 2 / s ** 2) * np.cos(2 * np.pi * h * (u - d)); art[:, i] += (1 + .2 * g.normal()) * np.outer(w1, f(.21, .06, 4.)) + (1 + .3 * g.normal()) * np.outer(w2, f(.33, .08, 3.)) + np.outer(w3, f(.25, .05, 5.)); ld[1, i] += 90 * f(0., .008) + 25 * f(.25, .04); ld[0, i] += 9 * f(0., .008) + 14 * f(.3, .05)
    turns = np.cumsum(np.linspace(2.3990, 2.3998, n)) / 250.; pump = sum(2. / (k / 5) * np.cos(2 * np.pi * k * turns + g.uniform(0, 6)) * g.uniform(.5, 1.5, 43)[:, None] for k in range(5, 20)); s = np.arange(500) / 250.; left = np.stack([sum(g.normal() * np.sin(2 * np.pi * f * s + g.uniform(0, 6)) for f in (8, 16, 24, 32, 40)) for _ in range(43)]); chg = 1 + np.cumsum(g.normal(size=c.NVOL)) * .1
    y = c.B @ x + art + pump + (left[:, None] * chg[None, :, None]).reshape(43, -1) + 25 * np.stack([smooth(.02, .2) for _ in range(43)]); y[c.PAIRS.index(noisy)] += 150 * smooth(1, 40); return y, ld, x[:34] - .5 * (x[34] + x[35]), r * 250.
def logpower(v): return np.log((v[:, :v.shape[1] // 500 * 500].reshape(len(v), -1, 500) ** 2).mean(2) + 1e-6)
def test_pairs():
    """The 43 pairs tie all 36 electrodes together; around a closed loop they add up to zero; every person's matrix gives the electrodes back exactly, except those that are cut off."""
    assert np.linalg.matrix_rank(c.B) == 35 and len(set(c.PAIRS)) == 43; x = np.random.default_rng(0).normal(size=(36, 50)); ref = x[:34] - .5 * (x[34] + x[35]); loop = [("Cz-C3", 1), ("C4-Cz", 1), ("CP2-C4", 1), ("CP2-Pz", -1), ("Pz-CP1", -1), ("CP1-C3", -1)]; assert np.abs(sum(k * c.B[c.PAIRS.index(p)] for p, k in loop)).max() == 0
    for s, bad in c.LEFT_OUT.items():
        W, cut = c.matrix(bad); y = c.B @ x; y[[i - 1 for i in bad]] = 1e6; e = np.abs(W[:34] @ y - ref).max(1); off = [c.SCALP[i] for i in np.flatnonzero(e > 1e-6)]; assert (cut > 0) == (s in (8, 16)); assert off == {8: ["P8", "PO8"], 16: c.SCALP}.get(s, []), (s, off)            # person 16: the right mastoid is cut off too, so every electrode depends on the guess
def test_ends():
    """The spike in the last 20 ms and the jump in the first 3 ms go, nothing else changes; samples keep their time."""
    g = np.random.default_rng(0); x = np.cumsum(g.normal(size=(3, 8000)), 1); y = x.copy(); y[:, -20:] += 5000; y[:, :3] -= 3000; z = c.ends(y); assert np.array_equal(z[:, 3:-20], x[:, 3:-20]) and np.abs(np.diff(z, axis=1)).max() < 20
    t = np.arange(8000) / 1000.; q = c.down(np.sin(2 * np.pi * 10 * t)[None])[0]; assert len(q) == 2000 and np.abs(q - np.sin(2 * np.pi * 10 * np.arange(2000) / 250.))[50:-50].max() < 1e-3
def test_loops():
    """Second version: the loops are blind to any electrode voltages; artifact that they carry goes out of the electrodes, EEG stays; and EEG that gets into the loops by wrong gains (5%) stays too, thanks to the guard."""
    F = c.free_loops(c.LEFT_OUT[12]); W = c.matrix(c.LEFT_OUT[12])[0]; assert F.shape == (7, 43) and np.abs(F @ c.B).max() < 1e-12
    g = np.random.default_rng(3); n = 85000; m = lambda k, *f: c.band(g.normal(size=(k, n)), *f, 3); v = g.normal(size=(36, 12)) @ m(12, 2., 20.); v = v / v.std() * 8; art = g.normal(size=(43, 2)) @ m(2, 3., 12.); art = art / art.std() * 8; gain = 1 + .05 * g.normal(size=43)[:, None]
    E, A = (W @ c.B @ v)[:35], (W @ art)[:35]; size = lambda y: np.sqrt((y ** 2).mean()); left = lambda x, guard: (lambda C: C - c.told(C, F @ x, F, guard))((W @ x)[:35])
    r = size(left(c.B @ v + art, c.GUARD) - E) / size(A); k = {q: float((left(gain * (c.B @ v), q) * E).sum() / (E * E).sum()) for q in (0., c.GUARD)}; print(f"artifact left {100 * r:.0f}%; size of the EEG after the loop step when gains are 5% off: {k[0.]:.2f} without the guard, {k[c.GUARD]:.2f} with it"); assert r < .2 and k[c.GUARD] > .9
def whole_chain(**k):
    x, ld, truth, r = make(**k)
    Y, ecg, rp, bad, log, _ = c.clean(x, ld, 12); print({k: v for k, v in log.items() if k not in ("loudness", "to_pred", "corr_pred", "unlike")}); T = c7.hp(truth); assert Y.shape == T.shape == (34, 85000) and log["lead"] == 47
    ok = [i for i in range(34) if c.SCALP[i] not in bad]; out = {}
    for b, (lo, hi) in dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30)).items(): a, e = logpower(c7.band(T, lo, hi, 4)), logpower(c7.band(Y, lo, hi, 4)); out[b] = np.array([np.corrcoef(p, q)[0, 1] for p, q in zip(a, e)])
    print("correlation of 2 s log power with the truth, median and lowest electrode:", {b: (round(float(np.median(v[ok])), 2), round(float(v[ok].min()), 2)) for b, v in out.items()}); d = np.array([(rp - q)[np.argmin(np.abs(rp - q))] for q in r]) / 250.; m = np.median(d); print("beats within 50 ms: %.3f, extra %d, R wave off by %.0f ms, minutes started again: %s" % (np.mean(np.abs(d - m) < .05), ((rp >= 0) & (rp < 85000)).sum() - len(r), 1000 * m, log["restarted"]))
    e = c7.band(Y - T, 1., 45.)[ok]; v = np.median(np.sqrt((e.reshape(len(ok), 170, 500) ** 2).mean(2)), 0); print("error by volume, uV: first %.1f second %.1f middle %.1f last %.1f" % (v[0], v[1], np.median(v), v[-1])); return out, ok, np.mean(np.abs(d - m) < .05), v, bad
def test_whole_chain():
    out, ok, found, v, bad = whole_chain(); assert found > .98; assert all(np.median(q[ok]) > .85 for q in out.values()), {b: np.median(q[ok]) for b, q in out.items()}; assert max(v[0], v[1], v[-2], v[-1]) < 3 * np.median(v)
if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    for f in (test_pairs, test_ends, test_loops, test_whole_chain): f(); print(f.__name__, "passed", flush=True)
