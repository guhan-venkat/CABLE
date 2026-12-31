"""The released model on made-up EEG: nothing here says how accurate it is, only that a fresh copy does what the README says."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cable
import gaps

FS, TR, VOLUMES = 250, 2.1, 120


def recording(seed=0, seconds=VOLUMES * TR):
    """26 channels of noise with a 1/f spectrum and a 10 Hz rhythm that comes and goes, in microvolts"""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    f = np.fft.rfftfreq(n, 1 / FS)
    sources = np.fft.irfft(np.fft.rfft(rng.standard_normal((26, n))) / np.maximum(f, 0.5) ** 0.5, n)
    t = np.arange(n) / FS
    sources[:3] += 2 * np.sin(2 * np.pi * 10 * t) * (1 + np.sin(2 * np.pi * t / 40))
    x = rng.standard_normal((26, 26)) @ sources
    return 15 * x / x.std()


def heartbeats(seed=0, seconds=VOLUMES * TR):
    rng = np.random.default_rng(seed)
    return np.cumsum(0.9 + 0.05 * rng.standard_normal(int(seconds / 0.9)))


@pytest.fixture(scope="module")
def eeg():
    return recording()


@pytest.mark.parametrize("name", ["cable_eeg.npz", "cable_eeg_heart.npz"])
def test_predictions(name, eeg):
    model = cable.load(ROOT / "weights" / name)
    beats = heartbeats() if "heart" in name else ()
    y = cable.predict(model, eeg, FS, TR, VOLUMES, beats)
    assert y.shape == (VOLUMES, 7) and len(model["signals"]) == 7
    assert np.isnan(y[0]).all() and np.isfinite(y[12:]).all()
    assert y[12:].std(0).min() > 0


def test_only_the_past_counts(eeg):
    """other EEG from volume 80 on leaves every earlier prediction as it was"""
    model = cable.load(ROOT / "weights" / "cable_eeg.npz")
    other = eeg.copy()
    cut = int(80 * TR * FS)
    other[:, cut:] = recording(1)[:, cut:]
    a, b = (cable.predict(model, x, FS, TR, VOLUMES) for x in (eeg, other))
    assert np.array_equal(a[12:81], b[12:81])
    assert not np.allclose(a[90:], b[90:])


def test_running_recording(eeg):
    """samples in packets of 0.1 s give the same values as the finished recording"""
    model = cable.load(ROOT / "weights" / "cable_eeg.npz")
    want = cable.predict(model, eeg, FS, TR, 60)
    live, sent = cable.Live(model, FS), 0
    for k in range(60):
        while sent + 25 <= int(k * TR * FS + 1e-6):
            live.push(eeg[:, sent:sent + 25])
            sent += 25
        if k >= 12:
            assert np.allclose(live.volume(k * TR), want[k], atol=1e-6)


def test_gaps(eeg):
    """known volumes stay as they are; missing ones come with an expected error"""
    model = cable.load(ROOT / "weights" / "cable_gaps.npz")
    rng = np.random.default_rng(3)
    fmri = np.apply_along_axis(lambda x: np.convolve(x, np.ones(6) / 6, "same"), 0, rng.standard_normal((VOLUMES, 7))) * 50 + 1000
    holes = fmri.copy()
    holes[60:80] = np.nan
    filled, sd = gaps.fill(model, eeg, FS, TR, holes, heartbeats())
    known = np.r_[0:60, 80:VOLUMES]
    assert np.array_equal(filled[known], fmri[known]) and (sd[known] == 0).all()
    assert np.isfinite(filled[60:80]).all() and (sd[60:80] > 0).all()


def test_warnings(eeg):
    """weights with heartbeats used without any, and missing volumes at another repetition time"""
    with pytest.warns(UserWarning, match="heartbeats"):
        cable.predict(cable.load(ROOT / "weights" / "cable_eeg_heart.npz"), eeg, FS, TR, 14)
    with pytest.warns(UserWarning, match="repetition time"):
        gaps.fill(cable.load(ROOT / "weights" / "cable_gaps.npz"), eeg, FS, 0.8, np.zeros((40, 7)), ())
