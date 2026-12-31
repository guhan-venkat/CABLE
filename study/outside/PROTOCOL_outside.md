# Does CABLE work on EEG recorded outside the scanner? Locked protocol

Written before any prediction was compared with any fMRI. Time of the lock and checksums: `LOCK.txt` (copy on the machine: `/data/outside/LOCK.txt`).

## Question
CABLE predicts fMRI signals from scalp EEG in people it has never seen. All its training and testing used EEG recorded inside a running scanner.
Does the same model work on EEG recorded outside the scanner?

NATVIEW (Telesford et al. 2023, 10.1038/s41597-023-02458-8) allows a test. Each of its 22 adults did the same flickering checkerboard task three times on a day:
outside the scanner in an unshielded room (`out`), inside with the scanner off (`off`), and inside during fMRI (`on`). Five cycles of 20 s rest and 20 s of 12 Hz flicker.
The prediction from the outside EEG is lined up by the stimulus markers with the real fMRI of the same person.

## What was looked at before the lock
- File headers, markers, EEG quality, raw spectra and the size and timing of the flicker response in the EEG of all recordings. Head motion.
- A colleague's clock check on this data set: stimulus against EEG alone and stimulus against fMRI alone (the occipital pole follows the checkerboard with r .04 to .84 in single runs). So we know that the
  real fMRI responds and with which sign.
- In the EEG alone (`eeg_check.py`, all recordings): the flicker response starts 0.7 s after marker S 25 outside, 0.9 s with the scanner off, 0.8 s during fMRI, and ends 0.1 to 0.2 s after the block, so the markers line up the
  three kinds of EEG. The 12 Hz line is much stronger outside (median 34 times its neighbours; 5.5 with the scanner off, 5.7 during fMRI). Outside, power falls during the flicker at 4 to 7 Hz (-.41 log units), 8 to 11 Hz (-.32) and
  15 to 23 Hz (-.24) and rises at 11 to 13 Hz (+.59). During fMRI: -.27, -.18, -.09, +.19.
- Older result of this project: another version of the model on the released cleaned EEG of this data set, one person left out at a time, r about .22. No score of the current model on this data set was seen.
- The whole code ran once on noise in place of all fMRI (two members, two settings, 40 shuffles): outside cuneus r .015, p = .69; the two forms of the model differ by less than .000001. Nothing else.

## Data
40 `out` and 40 `off` recordings, all with complete markers (one S 1, five S 10, five S 25, one S 99). `nat19-scan1-out` ends 0.07 s too early and is left out; nat19 has no usable fMRI anyway.
Rules, the same as in the two-day protocol, none looks at a relation or a score:
- fMRI runs (and the EEG recorded during them) are out if the largest framewise displacement is above 3 mm or the mean above 0.5 mm. Out: nat10-scan2, nat17-scan1, nat19-scan1, nat19-scan2.
- EEG recordings are out if less than half of the feature bins are usable.

Left: 36 checkerboard runs with fMRI in 21 people. 15 people have two usable days (nat04 to 08, 11 to 17, 20 to 22). Six have one (nat01, 02, 03, 09, 10, 18).

**Time zero.** A prediction is made for 98 virtual volumes of 2.1 s. Virtual volume 0 of an `out` or `off` recording starts at its marker S 1 minus the person's own offset between the first volume and
S 1 in the runs with fMRI (2.129 to 2.135 s). Volumes 12 on are scored (86 volumes, from 23 s after S 1: most of the flicker of cycle 1, all of cycles 2 to 5).

**Cleaning** (`out_eeg.py`). Same steps as for the EEG recorded during fMRI: drift, low-pass 85 Hz, 250 Hz, high-pass 0.5 Hz, bad-channel rules, spline interpolation, notches at 18.1, 36.2 and 54.3 Hz, FCz reference.
Not applied: the gradient step (no gradients) and, for `out`, the heartbeat step (no field). `off` gets the heartbeat step. One step more than inside: a notch at 60 Hz, before the bad-channel rules, because the mains line is
strong in `out` and `off` (decided from the spectra; nothing below 58 Hz is touched). Features (`out_feat.py`): the unchanged 26-channel features.
Check: for the inside runs this code gives exactly the feature files of the two-day work.

## Model
`lib/cablea.py`, unchanged (12 members, `../model/SPEC.md`). Nothing is tuned here except what the model always picks inside its training people. Six folds (22 people sorted, every sixth).
Of a left-out person nothing at all is in training. The recordings to predict carry no fMRI values, so none can leak.
- **Main arm `rest`: no checkerboard run in training**, only rest and films (244 runs in all, those of the left-out people taken away). The model cannot have learned the response to this task.
- Second arm `all`: with the other people's 36 checkerboard runs.
- A third arm (trained on another data set only) was planned if its features are on the machine. They are not, so it is left out.

For all 64 regions and for the shuffled-training null the same model is written as weights on the training fMRI (`out_model.py smooth`), with the setting picked on the seven signals.
It must give the same seven predictions; the largest difference is reported.

## Truth
Real checkerboard fMRI of the person, targets of `../fmri/retarget.py` (motion regression, 0.15 Hz low-pass). Only the part locked to the stimulus can be predicted from another recording.
So **every kind of EEG, the inside one too, is scored on the person's usable checkerboard run of the OTHER day** (all of them if there are several). People with one usable run: `out` and `off` are scored on that
run (for five people and one session of nat10 this is the same day), and `on` is left out.
Pairs of recording and run: `out` 39, `off` 39 (21 people), `on` 30 (15 people).
Score: Pearson r over volumes 12 on, pairs averaged inside a person, mean over people with a 95% t interval, two-sided sign flip over people.

## Primary test
r between the prediction from outside EEG (main arm) and the real **cuneus** signal, mean over 21 people, sign flip p < .05.
Prediction of the lead: +.25 (range 0 to +.5).

**Known danger.** The 12 Hz flicker adds 12 Hz power to the EEG. A model trained at rest may read it as alpha and give the wrong sign.

**Second condition for a claim.** In a block design a prediction locked to the stimulus has little left to get right but its sign and delay, and a model with a wrong link would give all people the same wrong or right sign.
So a test over people alone is weak. The noise test shows it: a model trained on noise gave a prediction that followed the flicker with the same sign in 13 of 15 people (sign flip p = .0004). The primary result is therefore also set against **shuffled training**: 1,000 models whose training fMRI was turned against the EEG, run by run, by a random number of volumes
(at least 20 from either end). They keep the rhythm of the fMRI, the EEG and all settings; only the link is broken. p = share of these models with a group mean at least as far from zero.

## What we will say
1. Mean above zero, sign flip p < .05 **and** shuffled training p < .05: "A model trained only on EEG recorded during fMRI, in other people at rest and watching films, predicts the cuneus response of new people from EEG recorded
   outside the scanner." Always with the limits below.
2. Mean above zero and sign flip p < .05, but shuffled training p of .05 or more: "The sign is right, but models with a broken link are right too often to call this evidence."
3. Sign flip p of .05 or more: "No evidence that it works outside", with the interval. Then we look for the reason in this order: inside EEG against the same truth, the notch version, the plain rule, the size of the real response.
4. Mean below zero with p < .05: "On this flicker the model gives the wrong sign." The notch version then says if the 12 Hz line is the reason.
5. If the plain version fails and the notch version works, we say so and call the notch what it is: a control named beforehand, not the main test.
6. `out` against `on` (and `off`): "as good as inside" only if the whole 95% interval lies within .05 of zero; "worse outside" if the interval is below zero; otherwise "no difference seen", with the interval.
7. If another person's outside EEG does as well as the person's own: "This shows the response that all people share, nothing personal."
8. Anything the second arm gains over the main arm is a learned response to this task, not a better link between EEG and fMRI.

## Secondary, all reported, p values not corrected
1. Mean of the seven signals (expected +.10), each signal alone, the second arm.
2. `out` minus `on`, `out` minus `off`, `off` minus `on`, paired over people on the same sessions and the same fMRI (expected within .05).
3. Ceiling: real fMRI of one day against the other day. References: the stimulus course (flicker blocks convolved with a standard response), the mean fMRI course of the other people, inside EEG against its own simultaneous fMRI.
4. Mean response over the cycle (cycles 2 to 5, 0 to 39 s), real and predicted, for the three kinds of EEG; r between the group means over the 40 points; size = mean of 26 to 39 s minus mean of 6 to 21 s.
5. Map: size of the response (slope on the stimulus course) in the 64 regions, predicted from outside EEG against real. Correlation over regions for the group mean and person by person.
   Two nulls. (a) The predicted course turned by a random part of a cycle, own turn for every person. A turned course keeps its map up to the sign, so this null mostly tests the sign. (b) Shuffled training. This one decides,
   because only it asks if the map itself could come from a model with a broken link. Ceiling: map of one day against the other day.

## Controls
- Prediction turned by random numbers of volumes, own turn for every person (20,000 draws), and the turn at which r is best.
- Another person's outside EEG: people of the same fold, so that the model has seen neither.
- `.f`: every band that touches 9 to 15 Hz filled with its mean over the recording (power 9-11, 11-13, 13-15 Hz; covariance 8-10, 10-13, 13-20 Hz; alertness too). This takes most of the alpha rhythm away as well.
- `.n`: narrow notches (1 Hz) at 12, 24, 36 and 48 Hz in the EEG before the features, in all three kinds of EEG. This takes only the flicker line away. Added by us because `.f` removes more than the flicker.
- Plain rule without training: 8 to 11 Hz power at O1, Oz, O2, log, sign turned, convolved with a standard response.

## Known limits, stated before the result
- Only the part locked to the stimulus is tested, in one task with a strong stimulus. Spontaneous changes outside the scanner cannot be tested this way.
- The truth comes from another day or, for six recordings, from another run of the day. That lowers all r.
- The order is always the same: outside, scanner off, during fMRI. The screens differ too (outside a desk monitor; the flicker runs at 11.99 Hz outside and 12.00 Hz inside).
- With 21 people who differ by SD .3, a mean of .20 is found with 80% power.
