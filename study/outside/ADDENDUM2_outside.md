# Second addendum to PROTOCOL_outside.md

Written after the main arm and tests A1 to A3 were read, and before any prediction of the second arm existed. Time and checksum: `LOCK_addendum2.txt`.

## Why
Main arm (rest and films in training), four regions that the flicker drives: r = +.016 from outside EEG and +.032 from EEG during fMRI. So the model fails there with both kinds of EEG.
Reason found in the training runs, without a model: the link between EEG power below 7 Hz and these regions is about zero at rest (+.03) and in films (+.02), but -.16 during the flicker. In the cuneus it is +.08, +.07 and +.07.
The model cannot know a link that is not in its training data.

The second arm has the other people's checkerboard runs in training, all recorded during fMRI. It can learn that link from inside EEG. So it answers a question that the main arm cannot answer, with a strong signal:
**if a link is learned from EEG recorded during fMRI, does it still hold for EEG recorded outside?**

## Test B1
Second arm (`all`), plain version, r between the prediction and the real fMRI of another day, mean of the four regions (occipital pole, inferior occipital gyrus, posterior calcarine cortex, descending occipital gyrus). Same people, truth and score as before.
- Conditions: sign flip p < .05 and shuffled training p < .05. The shuffled models break the link in the checkerboard runs too.
- Guess: outside +.25 (0 to +.45), scanner off +.30, during fMRI +.30. Notch version about the same.
- Reference: the mean fMRI course of the other people gets +.55 and the stimulus course +.53, without any EEG. The model has no access to the stimulus, only to the EEG.

## Test B2
`out` minus `on` and `out` minus `off`, second arm, four regions. Same rule as in the protocol: "as good as inside" only if the whole 95% interval lies within .05 of zero, "worse outside" if it lies below zero, otherwise "no difference seen".
- Guess: -.05, not significant. The 12 Hz line is six times stronger outside, which could make it worse.

## What this can and cannot show
It is a learned response to this task (protocol, statement 8), not a new link between EEG and fMRI. It counts as a second look. It shows whether the step from inside to outside EEG costs accuracy when there is something to lose.
