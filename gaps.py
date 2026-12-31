# SPDX-License-Identifier: GPL-3.0-only
"""Missing fMRI volumes of a finished scan, estimated from the EEG, the heartbeats and the volumes that were measured.

    import cable, gaps
    model = cable.load("weights_gaps.npz")
    filled, sd = gaps.fill(model, eeg, fs, tr, fmri, beats)

eeg      26 channels x samples, microvolts, channels as in cable.CHANNELS, first sample = trigger of the first volume
fmri     volumes x signals in the order of model["signals"], before any temporal filter, NaN where a volume is missing
beats    times of the R peaks in seconds after the first sample

Returns the signals with the missing volumes filled in, in the units of the input, and the expected error (SD) of every
filled volume, zero elsewhere. Filled volumes are estimates. Mark them as such, and do not count them as measurements in
a later statistical test. A temporal filter comes after the filling, never before: a filter spreads a missing volume into
its neighbours. Volumes 0 to 11 are not used and not filled, because the model needs 24 s of EEG.

The released weights are for a repetition time near 2.1 s, that of the scans they were fitted on: the noise is described
volume by volume, so at another repetition time the estimates and their errors are wrong.

The model: a signal is X (w + d) + e. X holds what EEG and heart say (delays from 12 s after to 24 s before the volume),
w the weights of the population, d how this person's weights differ, e a slow noise with a known autocovariance. Known and
missing volumes are then jointly Gaussian, and the estimate is the conditional mean. How large d may be is learned from
the scan itself: for eight sizes, every stretch of 20 known volumes is predicted from the others, and the sizes are
averaged with weights that fall with the error.
"""
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, toeplitz

import cable

FIRST = 12                                                       # first volume with 24 s of EEG before it
SIZES = np.array([0, 1, 2, 4, 8, 16, 32, 64]) * 1e-4             # variance of d
OFFSET = 100.0                                                   # variance of the unknown mean of a scan
STRETCH = 20                                                     # known volumes that are left out together


def standardize(x):
    return np.clip((x - x.mean(0)) / (x.std(0) + 1e-9), -3, 3)


def regressors(model, eeg, fs, tr, n_volumes, beats):
    """what EEG and heart say about every volume from FIRST on; the columns are smooth functions of the delay"""
    live = cable.Live(model, fs)
    for t in beats:
        live.beat(t)                                             # the scan is over, so all beats may be passed at once
    live.push(eeg)
    out = []
    for m in live.members:
        lam = model[f"{m}.lam"]
        out.append(standardize(np.array(live.components[m])) * np.sqrt(lam / lam[0]))
    heart = standardize(np.array(live.heart_raw)) * np.sqrt(model["gap.h"])
    row = np.clip(np.round(np.arange(FIRST, n_volumes) * tr / cable.ROW - 0.5).astype(int), 0, live.rows - 1)
    B = model["gap.lags"]                                        # delays (15 rows after to 30 rows before) x functions

    def lagged(Z):
        lags = np.arange(-15, 31)
        F = [np.where(((row - k >= 0) & (row - k < len(Z)))[:, None], Z[np.clip(row - k, 0, len(Z) - 1)], 0) for k in lags]
        return np.einsum("nlk,lb->nbk", np.stack(F, 1), B).reshape(len(row), -1)

    return [np.hstack([lagged(z), lagged(heart)]) for z in out]


def stretches(known):
    """the known volumes in stretches of at most STRETCH neighbours, as positions in `known`"""
    cut = np.r_[0, np.where(np.diff(known) != 1)[0] + 1, len(known)]
    out = []
    for a, b in zip(cut[:-1], cut[1:]):
        out += np.array_split(np.arange(a, b), max(1, int(round((b - a) / STRETCH))))
    return out


def left_out_error(inverse, z, parts):
    """sum of squared errors when each stretch is predicted from all others, in closed form"""
    sse = 0.0
    for b in parts:
        e = np.linalg.solve(inverse[np.ix_(b, b)], z[b])
        sse += e @ e
    return sse


def fill_member(X, model, m, y, known, missing):
    """conditional mean and variance of the missing volumes, one member of the model"""
    w, C = model[f"{m}.gap.w"].astype(float), model[f"{m}.gap.C"].astype(float)
    n_eeg = len(C) - 2 * model["gap.lags"].shape[1]              # the weights of the heart stay those of the population
    mean, S = X @ w, model[f"{m}.gap.noise"]
    full = X @ C @ X.T + 0.3 * X[:, :n_eeg] @ X[:, :n_eeg].T
    parts, N = stretches(known), len(X)
    out, var = np.zeros((len(missing), y.shape[1])), np.zeros((len(missing), y.shape[1]))
    for s in range(y.shape[1]):
        noise = toeplitz(np.r_[S[s], np.zeros(max(0, N - len(S[s])))][:N]) + OFFSET
        p, v, score = [], [], []
        for size in SIZES:
            K = noise + size * full
            A, B = K[np.ix_(known, known)], K[np.ix_(missing, known)]
            f = cho_factor(A, lower=True)
            inverse = cho_solve(f, np.eye(len(A)))
            z = inverse @ (y[:, s] - mean[known, s])
            p.append(mean[missing, s] + B @ z)
            v.append(np.maximum(np.diag(K)[missing] - ((B @ inverse) * B).sum(1), 1e-9))
            score.append(-0.5 * left_out_error(inverse, z, parts) - 2 * np.log(max(size / 1e-4, 1)))
        weight = np.exp(np.array(score) - max(score))
        weight = (weight / weight.sum())[:, None]
        p, v = np.array(p), np.array(v)
        out[:, s] = (weight * p).sum(0)
        var[:, s] = (weight * (v + (p - out[:, s]) ** 2)).sum(0)
    return out, var


def fill(model, eeg, fs, tr, fmri, beats):
    if abs(tr - 2.1) > 0.11:
        warnings.warn(f"the released weights are for a repetition time near 2.1 s, not {tr} s: estimates and errors will be wrong")
    fmri = np.array(fmri, float)
    lost = np.isnan(fmri[FIRST:]).any(1)
    known, missing = np.where(~lost)[0], np.where(lost)[0]
    error = np.zeros_like(fmri)
    if not len(missing):
        return fmri, error
    centre, scale = fmri[FIRST:][known].mean(0), fmri[FIRST:][known].std(0) + 1e-9
    y = (fmri[FIRST:][known] - centre) / scale
    X = regressors(model, eeg, fs, tr, len(fmri), beats)
    names = [m for m in cable.MEMBERS if f"{m}.V" in model]
    done = [fill_member(x, model, m, y, known, missing) for m, x in zip(names, X)]
    fmri[FIRST + missing] = np.mean([d[0] for d in done], 0) * scale + centre
    error[FIRST + missing] = np.sqrt(np.mean([d[1] for d in done], 0)) * scale
    return fmri, error
