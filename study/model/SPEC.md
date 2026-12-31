# The new CABLE, written so that someone can rebuild it without our code

One Bayesian linear model with three uses: a new person with no fMRI, a person with a little fMRI, and a scan with gaps.
Code: `cablea.py` (sections 1 to 5), `fill.py` (section 6), `score.py`, `score_fill.py` (section 7).

## 0. From the recordings to the inputs

**EEG to features** (`experiments/bridge009/b9feat2.py`, function `frozen_families`; built for every data set by `build/build.py`). Input: the 26 channels in uV at 250 Hz, sample 0 at the trigger of the first volume.
Window k (k = 0, 1, ...) ends at sample e_k = round((k + 1) 0.8 x 250) and has L = 500 or 1,000 samples (2 or 4 s); windows that would start before sample 0 are missing. No operation on the EEG looks ahead.
All band-pass filters are `scipy.signal.butter(4, [lo, hi], "band", fs=250, output="sos")` with `sosfilt`, forwards only, started at rest at sample 0.
- *Missing channels.* Channels of the list below that a recording lacks are interpolated by spherical splines (MNE 1.13.2, `interpolate_bads`, montage `standard_1005`) from all channels it has; further channels are then dropped.
- *Rejection.* If any of the 26 channels exceeds 500 uV in absolute value in the newest 0.8 s, all power and covariance features of that window without alignment, and those of the family `ea_`, are missing (for `ea_` the rule looks at the aligned signal). `valid` is taken from `cf2`.
- *Power, `cf2`, `cf4`.* The signal in the reference of the recording is band-passed at 1 to 45 Hz; a window is multiplied by `numpy.hanning(L)`; power = squared magnitude of the discrete Fourier transform, averaged over the frequencies f with lo <= f < lo + 2 for lo = 1, 3, ..., 43; feature = natural logarithm (of the value + 1e-30).
- *Covariance, `cc7_2`, `cc7_4`.* The average of the 26 channels is subtracted. In each of the bands 1-4, 4-8, 8-10, 10-13, 13-20, 20-30, 30-45 Hz: covariance C of the filtered window (`numpy.cov`, + 1e-12 I), divided by its trace; matrix logarithm; the 351 numbers of the upper triangle with the diagonal, those off the diagonal times sqrt(2). Order of the 2,457 columns: 7 x pair + band.
- *Alignment by one matrix, prefix `ea_`.* Average reference; 1 to 45 Hz band-pass; covariance of every complete segment of 8 s. The voltages (average reference, not band-passed) of segment j are multiplied by W_j = R^(-1/2), R = mean covariance of the segments before j, + 1e-3 trace(R)/26 on the diagonal. In the first segment W is a number, one over the root of the mean variance of that segment. Power and covariance are then computed from this signal as above.
- *Power aligned in every band, prefix `fa_`.* Average reference; 1 to 45 Hz band-pass; Hann window; for every 2 Hz band the real part of the cross-spectral matrix, averaged over the frequencies of the band: S(k). Every 10 windows (8 s) the reference becomes R = mean of S over all windows before the present one, + shrinkage x trace(R)/26 on the diagonal; W = R^(-1/2). Feature = logarithm of the diagonal of W S(k) W.
  Before the first reference exists: logarithm of the diagonal of S(k) divided by its mean. Shrinkage 1e-3 (`fa_cf2`, `fa_cf4`, `fa1_cf4`) or 1e-2 (`fa_cf2_s2`); `fa1_cf4` has 44 bands of 1 Hz.
- *Covariance aligned in every band, prefix `rc_`.* C(k) as for `cc7`, divided by its trace, + 1e-6 I. W = R^(-1/2) from the mean of C over all windows before the present one, renewed every 10 windows (sqrt(26) I before that). Feature = upper triangle of the matrix logarithm of W C(k) W, as above.
- *Reference of the recording.* FCz in all data sets but ds000116, where it is the mean of the two mastoids. Where a model trained on other data is applied to ds000116, its EEG is first re-referenced to an FCz interpolated by spherical splines. The average reference is used by all families but `cf2` and `cf4`.
- *UCL.* The authors' cleaned EEG is filtered forwards only by a 2nd-order Butterworth high-pass at 0.1 Hz and a notch at 50 Hz (Q = 25). Channels that do not agree with the spherical-spline prediction from the others at their place, or whose size is below 0.1 or above 5 times that of the median channel, are replaced (`ucl/ucl.py`).
- *Cleaning of the raw EEG* of ds003768, ds000116 and NATVIEW: `eeg/clean768.py`, `eeg/clean116.py`, `twoday/nat_eeg.py`; every step and constant stands at the head of these files.

**Images to signals** (`fmri/fmri2.py`; NATVIEW `twoday/nat_fmri.py`, UCL `ucl/ucl.py`). (1) Every slice is shifted to the middle of its TR (AFNI `3dTshift`, quintic; not at UCL, whose slice order stands neither in the headers nor in the README). (2) Rigid realignment in two passes, to the middle volume and to the mean of the first pass (AFNI `3dvolreg`).
(3) Mean image to T1 (ANTs, rigid, Mattes), T1 to MNI152NLin2009cAsym (ANTs, SyN); the 64 DiFuMo maps (2 mm, linear) and the brain mask (nearest neighbour) are brought into the space of the images. (4) Smoothing with 3 mm FWHM. (5) The six motion parameters, their six backward differences and polynomials of order 0 to 4 are regressed out in one step.
(6) Region signals = least-squares weights of the 64 maps in every volume (`nilearn` `NiftiMapsMasker`); global signal = mean over the brain mask after the same regression. NeuroBOLT: as released. ds006040: images preprocessed by the authors; motion, tissue signals and drifts regressed out by us, global signal = mean of the 64 regions.
Runs with a framewise displacement (Power, sphere of 50 mm) above 3 mm at any volume or above 0.5 mm on average are left out.
**Targets** (`fmri/retarget.py`). `Yraw`: these signals. `Ynb`: `butter(5, 0.15 / (0.5 / TR))`, `filtfilt` over the whole scan, minus the mean, divided by the 95th percentile of the absolute value. The names of the seven in the atlas are cuneus, Heschl's gyrus, middle frontal gyrus anterior, precuneus anterior, putamen, thalamus.

## 1. Inputs, as they are in the feature caches
- Time grid: bins of 0.8 s. Row t covers EEG up to the end of its bin and nothing later. `valid[t]` is True where every number of `cf2` in that row is finite (36,080 training rows of the 24 NeuroBOLT scans used at new sites); the rejection of artifacts leaves missing values there. A flag of the same name in the old NeuroBOLT cache differs in a few rows and is not used.
- 26 channels in the order Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fpz Fz Cz Pz POz Oz FT9 FT10 TP9 TP10.
- `cf2`, `cf4`: log power, 26 channels x 22 bands of 2 Hz from 1 Hz, in the last 2 s or 4 s. Column = 22 x channel + band; band b (from 0) covers 1 + 2b to 3 + 2b Hz. `cc7_2`, `cc7_4`: log covariance of the channels in 7 bands.
  Prefix `ea_`, `fa_`, `rc_`: the same after causal alignment (whole-signal, per-frequency, per-band re-centring). `fa_cf2_s2`, `fa1_cf4`: variants.
- Targets: 7 fMRI signals, low-passed at 0.15 Hz (`Ynb`) and as they are before that filter (`Yraw`) (cuneus, Heschl, anterior middle frontal gyrus, anterior precuneus, putamen, thalamus, global signal), one value per volume.
- Volume k (0, 1, ...) of repetition time TR is paired with row(k) = clip(round(k TR / 0.8 - 0.5), 0, T - 1); exact halves go to the even row, as numpy.round does in double precision.
  Only volumes 12 and later are used, for fitting and for scoring.
  Lag 1 is the first lag, so the newest EEG used ends before the volume starts.

## 2. Twelve members
| Member | Feature families |
|---|---|
| m01 | fa_cf2, rc_cc7_2 |
| m02 | fa_cf2, ea_cc7_2 |
| m03 | ea_cf2, rc_cc7_2 |
| m04 | fa_cf4, rc_cc7_4 |
| m05 | fa_cf2_s2 |
| m06 | ea_cf2, ea_cc7_2 |
| m07 | fa1_cf4 |
| m08 | ea_cf4, ea_cc7_4 |
| m09 | cf2, cc7_2 |
| m10 | cf4, cc7_4 |
| m11 | cf2 |
| m12 | cc7_2 |

Each member is fitted alone. The prediction is the plain mean of the twelve, in units of the standardised target.

## 3. From features to regressors (one member)
1. Rows with `valid` False become missing. Per column: carry the last value forward (0 before the first), then *running standardisation* (subtract the mean and
   divide by the SD of all rows so far, the present one included; the first two rows are 0), then a forward 2nd-order Butterworth high-pass at 0.002 Hz
   (`scipy.signal.butter(2, 0.002 / 0.625, "high")`, `lfilter`), then running standardisation again.
2. With two families, the second is multiplied by sqrt(D1 / D2) (D = number of columns), then the columns are put side by side.
3. Principal components of all valid rows of the training scans pooled: mean mu, the 40 largest eigenvectors V, their variances lam_1 >= ... >= lam_40.
4. Scores r = (x - mu) V for every row of every scan. Running mean m_t and running variance v_t of each score over rows 1..t of the scan.
   SD s_t = sqrt((1000 lam_j + t v_t) / (1000 + t)). z = (r - m_t) / s_t; the first two rows are 0. Clip z to [-3, 3] and multiply component j by sqrt(lam_j / lam_1).
5. Lags l = 1..30 rows (0.8 to 24 s), 0 before the scan starts. Smoothness prior over lags: K_ll' = exp(-0.5 ((l - l') 0.8 / 1.5)^2). Take its eigenvectors with
   eigenvalue above 0.001 of the largest, each times the square root of its eigenvalue (20 of them), and project the 30 lags on them. This gives G: 40 x 20 = 800 columns per volume.
6. *Alertness* of a scan: mean of `cf2` (never aligned, never standardised; missing rows filled forward) over the posterior channels P3 P4 O1 O2 P7 P8 Pz POz Oz and bands 5 and 6
   (9 to 13 Hz), minus the mean over the same channels and bands 2 and 3 (3 to 7 Hz). Causal exponential average with a time constant of 5 s, divided by its
   own start-up weight. Volume k gets the value of row(k) - 1, the newest bin that ends before the volume starts. Standardise these values with their mean and SD over the scored volumes
   of the training scans. Clip to [-3, 3]. Call it a_t.
7. Regressors X = [G, sqrt(g) a_t G]: 1,600 columns (800 when g = 0). Training scans are centred by their own mean; test scans are not.

## 4. Population model
Targets are standardised per scan. For training person p with all scans stacked: y_p = X_p (w + d_p) + e, w ~ N(0, I), d_p ~ N(0, rho I), e ~ N(0, lam I), rho = 0.3.
With S_p = X_p' X_p and b_p = X_p' y_p:  L = I + sum_p (lam I + rho S_p)^-1 S_p,  c = sum_p (lam I + rho S_p)^-1 b_p,  w_hat = L^-1 c, cov(w) = L^-1.
A new person's prediction is X w_hat.

## 5. Choosing g and lam
g in {0, 0.15, 0.3, 0.6}, lam in {1000, 3000, 10000, 30000}. For every pair, each training person is predicted by the model fitted without them (components and
scales stay those of all training people), the twelve members are averaged, and r is taken as in section 7. The best pair is used for all twelve members.

## 5b. The heart as a second input
Two numbers on the 0.8 s grid, from the times of the heartbeats up to that moment (`heart.py`): 60 divided by the mean of the last four beat intervals, and log(SD of the beat intervals of the last 12 s + 5 ms).
A beat counts from 0.2 s after its mark; intervals outside 0.4 to 1.8 s are dropped; with fewer than four intervals in 12 s the last values stay.
Both become the distance from the recording's own mean so far in units of its running SD (which starts from the training people's value with a weight of 75 rows), clipped at +-3,
and go through the lags of section 3 (0.8 to 24 s before the volume, 20 smooth functions): 40 columns H. The design is X = [G, sqrt(g) a G, sqrt(h) H].
h is one of 3, 10, 30, 100, picked as in section 5; one h for all members and signals. For g and lam only two pairs are offered at this step, the pair picked without the heart and the best pair with g = 0 (one pair where the two are the same), each with the four values of h; the best of these up to eight combinations is taken (`grid` in `cablea.py`).

## 6. When some of the person's own fMRI is known
theta = w + d for the new person has prior N(w_hat, v (L^-1 + rho I)) for the weights of the EEG inputs. The weights of the heart inputs stay close to w_hat: for them the term rho I is left out.
How far the weights may move is learned from the person's known volumes, one signal at a time. For each v out of 0, .0001, .0002, .0004, .0008, .0016, .0032, .0064 the model gives its
conditional mean of the unknown volumes (below). The eight are averaged with weights proportional to exp(-SSE_v / 2) / max(v / .0001, 1)^2, where SSE_v is the sum of squared errors, in units of
the signal's variance, with which v predicts every stretch of 20 known volumes from the other known volumes (closed form, `side/loo_check.py`). In the code: EVID set, arm `fin`.
The first version had one v = 0.002 for everyone and let the weights of the heart move as well (arm `full`). It failed two locked tests (P3 and G3) and is shown for comparison only.
The noise e of one signal is stationary with autocovariance s(tau). It is estimated on the training people: residuals of every one of them under the model fitted
without them, centred per scan; autocovariance averaged over scans (divided by the scan length); times a linear taper that reaches 0 at 90 volumes; negative values of its spectrum removed.
Known volumes of a scan are standardised by their own mean and SD. Each scan also has an unknown constant with variance 100.
Then known and unknown volumes are jointly Gaussian with mean X w_hat and covariance  X v (L^-1 + rho I) X' + s(|i - j|) within a scan + 100 within a scan,
and the prediction is the conditional mean of the unknown ones. Members are averaged at the end.
- `first|m`: the first round(60 m / TR) volumes from volume 12 on are known (86, 229 and 314 volumes for 3, 8 and 11 minutes at TR 2.1 s); nothing of the person's other scan is used.
- `other|k`: k other scans of the person are known, nothing of the scan itself.
- `own`: the person's data without the training people: theta ~ N(0, 0.003 I), same noise model.

**Gaps.** Which volumes are hidden, counted from volume 12 (volume 12 is number 0 here):
- `gap|g`: the scan is cut into stretches of g volumes. In pass 1 the 1st, 3rd, 5th ... stretch is hidden and rebuilt from the rest, in pass 2 the others. Scans shorter than 3 g are left out.
- `sparse|k`: only numbers 0, k, 2k, ... are known. One pass.
- `motion|c` (c = 1, 2, 3): the volumes that other people's scans lose to head movement (`motion_masks.npz`; masks one after another in random order until the scan is full; the draw depends on the scan's name and c). One pass.
- `motionx|c`: the same volumes, and the EEG recorded during them is thrown away too: every row whose window of up to 4 s touches a hidden volume counts as rejected.
- `gapother|g`: as `gap|g`, with up to three other scans of the person known as well. All other gap tasks use nothing but the scan itself.

The targets of section 1 went through a zero-phase 0.15 Hz low-pass over the whole scan, so the
neighbours of a hidden volume already hold part of it. Gap tasks therefore start from the *unfiltered* signals:
1. w, L and the residuals are computed a second time with the unfiltered training targets (each scan standardised), giving weights and a noise autocovariance for unfiltered fMRI.
2. The visible unfiltered volumes are standardised by their own mean and SD; the conditional mean of the hidden ones is taken as above.
3. The completed scan (volumes 0 to 11 as measured) is put back in its own units and filtered: 5th-order Butterworth low-pass, 0.15 Hz, forwards and backwards (`filtfilt`).
4. r between the hidden volumes of this scan and of the filtered target, inside each pass; the two passes are averaged.
- Without EEG (`plain`): the same with X = 0 and s taken from the unfiltered training targets themselves. `line`: straight line between visible volumes, then steps 3 and 4.
- `joint`: without EEG, all seven signals together. Autocovariances and lagged covariances between signals from the unfiltered training targets, the covariances between different signals times 0.7,
  tapered as above; every signal has its own unknown constant. The strongest of ten fills without EEG on the development people, therefore the comparator.
- `cubic`: cubic spline through the visible volumes. `lomb`: Lomb-Scargle fill (Power et al. 2014).
- `popn`: X w as prior mean, but no personal weights (v = 0).
- `sham`: X of a training scan in place of the scan's own, for the prior mean and for the personal weights.
- `half`: mean of the population prediction and of `own`.

**Uncertainty.** The variance of the prediction error of an unknown volume is the conditional variance of the same Gaussian; `cover` is the share of unknown volumes inside +- 1.96 SD.

## 6b. Offline version
For scans that are already finished, EEG after the volume may be used. Two changes to section 3: in step 4 scores are standardised by the mean and SD of the whole scan
instead of the running ones; in step 5 lags run from -15 to 30 rows (12 s after to 24 s before the volume) with the same smoothness prior. g and lam are those picked for the
causal version. Everything else is the same. The causal version is the main one; the offline one is only used for finished scans and gaps, and always named.

## 7. Score
Pearson r between prediction and target over the scored volumes of a scan, for each signal; mean of the 7 signals; scans averaged within a person; mean over people.
`first` tasks: all arms are scored on the same volumes, those later than the longest calibration (11 minutes) plus 10: volumes 336 to 574 of a NeuroBOLT scan.
Gap tasks: r and error inside each pass, then averaged. Error: root mean square of prediction minus target over the scored volumes, divided by the SD of the filtered scan (volumes 12 on).

## Controls for alertness
- `sham`: alertness of 10 training scans, evenly spaced from the least to the most alert; r averaged over them.
- `swap`: the scan's own average with another scan's changes over time.
- `level`: running average of the scan's own past.
