# SPDX-License-Identifier: GPL-3.0-only
"""CABLE predicts the fMRI signals of a person from the EEG, with weights learned from other people.

One file, numpy and scipy only.

    import cable
    model = cable.load("weights.npz")

    # a finished recording: 26 channels x samples in microvolts; the first sample is the trigger of the first volume
    y = cable.predict(model, eeg, fs, tr, n_volumes)            # volumes x signals, names in model["signals"]

    # the same, while the recording is running
    live = cable.Live(model, fs)
    live.push(new_samples)                                      # 26 x any number of samples
    live.beat(t)                                                # an R peak at time t (s); only for weights trained with the heart
    y = live.volume(t)                                          # the volume whose trigger comes at time t (s)

Channels: cable.CHANNELS, in this order, against FCz or a reference close to it. The artifacts of the scanner and of the
heartbeat have to be removed before. Predictions are in standard deviations of each signal. They mean little in the first
24 s, before the model has seen all its delays.

What happens to the EEG, once every 0.8 s (a row):
  1. log power in bands of 2 Hz (1-45 Hz) and the log covariance of the channels in seven bands, from the last 2 or 4 s;
  2. alignment: both relative to the average of the recording so far (whitening with a reference updated every 8 s);
  3. each feature is standardized by its running mean and SD, high-pass filtered at 0.002 Hz, and standardized again;
  4. 40 principal components of the training people, over the last 24 s, enter a weighted sum.
Twelve such models with different features are averaged. No step uses EEG recorded after the row, with one exception: the
first 8 s are read at once, to set the first scale of the alignment.
"""
import warnings

import numpy as np
from scipy.signal import butter, sosfilt

CHANNELS = ("Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fpz Fz Cz Pz POz Oz FT9 FT10 TP9 TP10").split()
POSTERIOR = [CHANNELS.index(c) for c in "P3 P4 O1 O2 P7 P8 Pz POz Oz".split()]
BANDS = [(1, 4), (4, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 45)]     # Hz, for the covariances
C = len(CHANNELS)
ROW = 0.8                # s
UPDATE = 10              # rows between two updates of the alignment
LAGS = 30                # delays, in rows
LIMIT = 500.0            # microvolts; a row with a larger value keeps the last valid features
UPPER = np.triu_indices(C)
SCALE = np.where(UPPER[0] == UPPER[1], 1.0, np.sqrt(2.0))

# Features of the twelve members. Power: (alignment, window in s, width of the bands in Hz, shrinkage of the reference).
# Covariance: (alignment, window in s). "freq": a reference for each frequency band of the power; "band": for each band of
# the covariance; "whole": one reference for the whole signal; "none": no alignment.
MEMBERS = {
    "m01": (("freq", 2, 2, 1e-3), ("band", 2)),
    "m02": (("freq", 2, 2, 1e-3), ("whole", 2)),
    "m03": (("whole", 2, 2, 0), ("band", 2)),
    "m04": (("freq", 4, 2, 1e-3), ("band", 4)),
    "m05": (("freq", 2, 2, 1e-2), None),
    "m06": (("whole", 2, 2, 0), ("whole", 2)),
    "m07": (("freq", 4, 1, 1e-3), None),
    "m08": (("whole", 4, 2, 0), ("whole", 4)),
    "m09": (("none", 2, 2, 0), ("none", 2)),
    "m10": (("none", 4, 2, 0), ("none", 4)),
    "m11": (("none", 2, 2, 0), None),
    "m12": (None, ("none", 2)),
}


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def whitener(R, floor=None):
    w, V = np.linalg.eigh(R)
    return (V / np.sqrt(w if floor is None else np.maximum(w, floor))) @ V.T


def shrink(R, by):
    return R + by * np.trace(R) / C * np.eye(C)


def log_matrix(M, floor):
    """upper triangle of the matrix logarithm, off-diagonal elements times sqrt(2)"""
    w, V = np.linalg.eigh(M)
    return ((V * np.log(np.clip(w, floor, None))) @ V.T)[UPPER] * SCALE


def unit_trace(x):
    S = np.cov(x)
    return S / np.trace(S)


class Filter:
    """Forward Butterworth band-pass that keeps its state and the last `keep` seconds of its output."""

    def __init__(self, band, fs, keep=4.0):
        self.sos = butter(4, band, btype="band", fs=fs, output="sos")
        self.state = np.zeros((len(self.sos), C, 2))
        self.past = np.zeros((C, 0))
        self.keep = int(round(keep * fs))

    def __call__(self, x):
        y, self.state = sosfilt(self.sos, x, axis=1, zi=self.state)
        self.past = np.concatenate([self.past, y], 1)[:, -self.keep:]
        return y


class Running:
    """Distance from the running mean in units of the running SD. With `prior`, the variance starts from that value with
    the weight of `n0` rows. The first two rows are zero."""

    def __init__(self, prior=None, n0=0.0, floor=1e-9):
        self.n, self.sum, self.squares, self.prior, self.n0, self.floor = 0, 0.0, 0.0, prior, n0, floor

    def __call__(self, x):
        self.n += 1
        self.sum = self.sum + x
        self.squares = self.squares + x ** 2
        if self.n <= 2:
            return np.zeros_like(x)
        mean = self.sum / self.n
        var = np.maximum(self.squares / self.n - mean ** 2, 0)
        if self.prior is not None:
            var = (self.n0 * self.prior + self.n * var) / (self.n0 + self.n)
        return (x - mean) / (np.sqrt(var) + self.floor)


class Clean:
    """Step 3 for one kind of feature. A row without valid features (None) keeps the last ones."""

    def __init__(self, size):
        self.b, self.a = butter(2, 0.002 * 2 * ROW, btype="high")
        self.last = np.zeros(size)
        self.z = np.zeros((2, size))
        self.before, self.after = Running(), Running()

    def __call__(self, x):
        if x is not None:
            self.last = x
        x = self.before(self.last)
        y = self.b[0] * x + self.z[0]
        self.z = np.stack([self.b[1] * x - self.a[1] * y + self.z[1], self.b[2] * x - self.a[2] * y])
        return self.after(y)


class Live:
    def __init__(self, model, fs):
        self.model, self.fs = model, fs
        self.members = [m for m in MEMBERS if f"{m}.V" in model]
        self.waiting = np.zeros((C, 0))                          # samples that do not fill a row yet
        self.rows = self.samples = 0                             # complete rows; samples in them

        # filters: the EEG as recorded, against the average reference, and aligned as a whole
        self.broad = {k: Filter((1, 45), fs) for k in ("none", "freq", "whole")}
        self.bands = {k: [Filter(b, fs) for b in BANDS] for k in ("none", "whole")}
        self.raw = np.zeros((C, 0))

        # references of the alignment
        self.segment, self.covariances, self.W = [], [], None
        kinds = [(i, k) for m in self.members for i, k in enumerate(MEMBERS[m]) if k]
        self.kinds = list(dict.fromkeys(kinds))
        self.reference = {k: dict(sum=0.0, n=0, W=None) for k in self.kinds}

        self.clean = {k: Clean(self.size(k)) for k in self.kinds}
        self.components = {m: [] for m in self.members}          # before the running standardization, for gaps.py
        self.scores = {m: [] for m in self.members}
        self.running = {m: Running(model[f"{m}.lam"].astype(float), 1000.0) for m in self.members}
        self.weights = {m: model[f"{m}.w"].astype(float) for m in self.members}

        self.alpha_theta, self.smooth, self.alertness, self.no_alertness = None, [0.0, 0.0], [], 0
        self.with_heart = "heart.var" in model
        self.beats, self.heart_now, self.heart_rows, self.no_heart = [], None, [], 0
        self.heart_raw = []                                      # before the running standardization, for gaps.py
        self.heart_running = Running(model["heart.var"].astype(float), 75.0, 0.0) if self.with_heart else None

    # ---------------------------------------------------------------------------------------------------- EEG in
    def push(self, x):
        """new samples, channels x time"""
        self.waiting = np.concatenate([self.waiting, np.asarray(x, float)], 1)
        while True:
            if self.W is None and not self.first_scale():
                return
            n = int(round((self.rows + 1) * ROW * self.fs)) - self.samples
            if self.waiting.shape[1] < n:
                return
            x, self.waiting = self.waiting[:, :n], self.waiting[:, n:]
            self.samples += n
            self.add_row(x)
            self.rows += 1

    def first_scale(self):
        """before any reference exists, the alignment as a whole is one scale taken from the first 8 s"""
        n = int(round(UPDATE * ROW * self.fs))
        if self.waiting.shape[1] < n:
            return False
        x = self.waiting[:, :n]
        y = Filter((1, 45), self.fs)(x - x.mean(0))
        self.W = np.eye(C) / np.sqrt(np.trace(np.cov(y)) / C)
        return True

    def add_row(self, x):
        self.raw = np.concatenate([self.raw, x], 1)[:, -int(ROW * self.fs):]
        centred = x - x.mean(0)
        aligned = self.W @ centred
        self.broad["none"](x)
        self.segment.append(self.broad["freq"](centred))
        self.broad["whole"](aligned)
        for f in self.bands["none"]:
            f(centred)
        for f in self.bands["whole"]:
            f(aligned - aligned.mean(0))
        if self.rows % UPDATE == UPDATE - 1:                     # the alignment as a whole for the next 8 s
            self.covariances.append(np.cov(np.concatenate(self.segment, 1)))
            self.segment = []
            self.W = whitener(shrink(np.mean(self.covariances, 0), 1e-3))

        valid = self.has(2) and not (np.abs(self.raw) > LIMIT).any()
        clean = {}
        for k in self.kinds:
            f = self.power(k[1]) if k[0] == 0 else self.covariance(k[1])
            clean[k] = self.clean[k](f if valid else None)
        for m in self.members:
            parts = [clean[i, k] for i, k in enumerate(MEMBERS[m]) if k]
            x = np.concatenate([p * np.sqrt(len(parts[0]) / len(p)) for p in parts])
            r = (x - self.model[f"{m}.mu"]) @ self.model[f"{m}.V"]
            self.components[m].append(r)
            z = self.running[m](r)
            lam = self.model[f"{m}.lam"]
            self.scores[m].append(np.clip(z, -3, 3) * np.sqrt(lam / lam[0]))
        self.add_alertness(valid)
        if self.with_heart:
            self.add_heart()

    def has(self, seconds):
        return self.samples >= int(round(seconds * self.fs))

    def size(self, kind):
        i, k = kind
        return len(UPPER[0]) * len(BANDS) if i else C * len(range(1, 45, k[2]))

    def spectrum(self, f, seconds, width):
        """Fourier coefficients of the last window and the frequencies that belong to every band"""
        n = int(round(seconds * self.fs))
        Z = np.fft.rfft(f.past[:, -n:] * np.hanning(n), axis=1)
        hz = np.fft.rfftfreq(n, 1 / self.fs)
        return Z, [(hz >= lo) & (hz < lo + width) for lo in range(1, 45, width)]

    def power(self, kind):
        """log power, channels x bands"""
        how, seconds, width, by = kind
        r = self.reference[0, kind]
        if self.rows % UPDATE == 0 and r["n"]:
            r["W"] = [whitener(shrink(R / r["n"], by)) for R in r["sum"]]
        if not self.has(seconds):
            return None
        Z, bands = self.spectrum(self.broad[how], seconds, width)
        if how != "freq":
            return np.log(np.stack([(np.abs(Z[:, b]) ** 2).mean(1) for b in bands], 1) + 1e-30).ravel()
        S = np.stack([np.real(Z[:, b] @ Z[:, b].conj().T) / b.sum() for b in bands])
        if r["W"] is None:
            p = [np.diag(s) / (np.trace(s) / C) for s in S]
        else:
            p = [np.einsum("ij,jk,ik->i", W, s, W) for W, s in zip(r["W"], S)]
        r["sum"], r["n"] = r["sum"] + S, r["n"] + 1
        return np.log(np.maximum(np.stack(p, 1), 1e-30)).ravel()

    def covariance(self, kind):
        """log covariance, pairs of channels x bands"""
        how, seconds = kind
        r = self.reference[1, kind]
        if self.rows % UPDATE == 0 and r["n"]:
            r["W"] = [whitener(R / r["n"], 1e-9) for R in r["sum"]]
        if not self.has(seconds):
            return None
        n = int(round(seconds * self.fs))
        S = [unit_trace(f.past[:, -n:]) for f in self.bands["whole" if how == "whole" else "none"]]
        if how != "band":
            return np.stack([log_matrix(s, 1e-12) for s in S], 1).ravel()
        S = np.stack(S) + 1e-6 * np.eye(C)
        M = C * S if r["W"] is None else [W @ s @ W for W, s in zip(r["W"], S)]
        r["sum"], r["n"] = r["sum"] + S, r["n"] + 1
        return np.stack([log_matrix(m, 1e-9) for m in M], 1).ravel()

    def add_alertness(self, valid):
        """alpha (9-13 Hz) minus theta (3-7 Hz) log power at the back of the head, averaged over the last seconds"""
        if valid:
            Z, bands = self.spectrum(self.broad["none"], 2, 2)
            p = np.log(np.stack([(np.abs(Z[POSTERIOR][:, b]) ** 2).mean(1) for b in bands], 1) + 1e-30)
            first = self.alpha_theta is None
            self.alpha_theta = p[:, 4:6].mean() - p[:, 1:3].mean()
            for _ in range(self.no_alertness if first else 0):
                self.step_alertness()
        if self.alpha_theta is None:
            self.no_alertness += 1
        else:
            self.step_alertness()

    def step_alertness(self):
        keep = np.exp(-ROW / 5.0)
        self.smooth = [keep * self.smooth[0] + (1 - keep) * self.alpha_theta, keep * self.smooth[1] + (1 - keep)]
        self.alertness.append(self.smooth[0] / self.smooth[1])

    # -------------------------------------------------------------------------------------------------- heart in
    def beat(self, t):
        """an R peak at time t, in seconds after the first sample"""
        self.beats.append(float(t))

    def add_heart(self):
        """heart rate over four beat intervals, and the log of the spread of the intervals over 12 s"""
        now, t = (self.rows + 1) * ROW, np.array(self.beats)
        gap = np.diff(t)
        ok = (gap > 0.4) & (gap < 1.8)
        t, gap = t[1:][ok] + 0.2, gap[ok]                        # a beat counts from 0.2 s after its peak
        recent = (t > now - 12) & (t <= now)
        first = self.heart_now is None
        if recent.sum() >= 4:
            g = gap[recent]
            self.heart_now = np.array([60 / g[-4:].mean(), np.log(g.std() + 0.005)])
        if self.heart_now is None:
            self.no_heart += 1
            return
        for _ in range(1 + (self.no_heart if first else 0)):
            self.heart_raw.append(self.heart_now)
            self.heart_rows.append(np.clip(self.heart_running(self.heart_now), -3, 3))

    # -------------------------------------------------------------------------------------------------- fMRI out
    def last(self, rows, row):
        """the 30 rows before `row`, the newest first, zero before the recording"""
        out = np.zeros((LAGS, len(rows[0]) if rows else 2))
        for lag in range(1, LAGS + 1):
            if 0 <= row - lag < len(rows):
                out[lag - 1] = rows[row - lag]
        return out

    def volume(self, t):
        """the signals of the volume whose trigger comes at time t (s), from EEG that ended before t; NaN in the first 8 s"""
        if self.W is None:
            return np.full(len(self.model["signals"]), np.nan)
        row = max(int(np.round(t / ROW - 0.5)), 0)
        if row > self.rows:
            raise ValueError("the EEG up to this volume has not been pushed yet")
        mean, sd = self.model["alertness"]
        a = np.clip((self.alertness[max(row - 1, 0)] - mean) / sd, -3, 3) if self.alertness else 0.0
        out = 0.0
        for m in self.members:
            w = self.weights[m]                                  # (fixed, and moving with alertness) x delays x components x signals
            w = w[0] + a * w[1] if len(w) > 1 else w[0]
            out = out + np.einsum("lk,lks->s", self.last(self.scores[m], row), w)
            if self.with_heart:
                out = out + np.einsum("lk,lks->s", self.last(self.heart_rows, row), self.model[f"{m}.heart"])
        return out / len(self.members)


def predict(model, eeg, fs, tr, n_volumes, beats=()):
    """A finished recording, passed to Live volume by volume: a volume is predicted before anything after its trigger is
    passed on. Volumes in the first 8 s are NaN. beats: times of the R peaks in seconds after the first sample, for the
    weights with heartbeats."""
    live, beats, sent, out = Live(model, fs), sorted(beats), 0, []
    if live.with_heart and not beats:
        warnings.warn("these weights expect heartbeats and none were given, so the heart adds nothing to the prediction")
    for k in range(n_volumes):
        while beats and beats[0] <= k * tr:
            live.beat(beats.pop(0))
        end = min(int(k * tr * fs + 1e-6), eeg.shape[1])
        live.push(eeg[:, sent:end])
        sent = end
        ready = round(k * tr / ROW - 0.5) <= live.rows and live.rows > 0
        out.append(live.volume(k * tr) if ready else np.full(len(model["signals"]), np.nan))
    return np.array(out)
