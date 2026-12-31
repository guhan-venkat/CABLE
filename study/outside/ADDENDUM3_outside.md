# Third addendum to PROTOCOL_outside.md

Written after the seven signals of the second arm were read, before its 64-region predictions were read and before the arm below was run. Time and checksum: `LOCK_addendum3.txt`.

## Why
In the second arm the other people's checkerboard runs are only 36 of 280 training runs and a few percent of the volumes. The seven signals hardly change (cuneus outside +.115 against +.111).
So tests B1 and B2 will probably also change little, and then they cannot say if a link learned inside holds outside. An arm that is trained on the checkerboard runs alone can.

## Test C1
Arm `chk`: same model, same folds, same members and grid, **trained only on the other people's 36 checkerboard runs, all recorded during fMRI**. Nothing of the test person. Plain version.
Score: r with the real fMRI of another day, mean of the four regions that the flicker drives. Conditions: sign flip p < .05 and shuffled training p < .05.
- Guess: during fMRI +.35, scanner off +.33, outside +.30.

## Test C2
`out` minus `on` and `out` minus `off` in the same four regions, plain and notch. Rule as in the protocol: "as good as inside" only if the whole 95% interval lies within .05 of zero, "worse outside" if it lies below zero, otherwise "no difference seen" with the interval.
- Guess: -.05 (from -.15 to +.05). Reason for a loss: the 12 Hz line is six times stronger outside than in training.

## What it can show
A link between EEG and fMRI that was learned from EEG recorded during fMRI, in other people, either holds for EEG recorded outside or it does not. It is a learned response to one task, so it says nothing about rest. Exploratory: it was planned after the main result.
