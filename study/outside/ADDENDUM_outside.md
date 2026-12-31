# Addendum to PROTOCOL_outside.md

Written after the main test was read and before any prediction for a region outside the seven signals existed. Time and checksum: `LOCK_addendum.txt`. The main protocol and its verdict rules stay as they are.

## What was known when this was written
- Main test, read once at 13:21 UTC: outside EEG against real cuneus, main arm, r = +.111 [.023, .198], sign flip p = .016, 21 people, 14 above zero. Scanner off +.119, during fMRI +.116 (15 people).
  The notch and the filled version give the same (+.115, +.115). Mean of seven signals +.013 [-.039, .065]. Another person's outside EEG +.114. Shuffled training: not read yet. Second arm: not fitted yet.
- The real fMRI alone, by region (slope on the stimulus course, 21 people): **the cuneus is not the region that the flicker drives.** Its mean response is -.12, it differs in sign between people, and its peak comes 4 to 6 s after the flicker ends.
  The flicker drives the occipital pole (+.60, t 21.6, all 21 people), the inferior occipital gyrus (+.56, t 13.8), the posterior calcarine cortex (+.56, t 11.9) and the descending occipital gyrus (+.39, t 11.8). No other region has t above 5.4.
  Day against day r in these four: .50, .45, .50, .26; in the cuneus .23.

So the protocol asked its question in a region that answers weakly. The question belongs in the four regions above. They are chosen from the real fMRI alone.

## Test A1
Same model, same people, same truth, same score. r between the prediction from outside EEG (main arm `rest`, no checkerboard in training) and the real fMRI, **mean of the four regions**.
- Two conditions, as in the protocol: sign flip over people p < .05 and shuffled training p < .05 (the same 1,000 turns).
- Version: plain first. The notch version (`.n`) is read beside it, because here the known danger is real: if the model reads the 12 Hz line as alpha, it predicts a fall where the fMRI rises, and more so outside, where the line is six times stronger.
- Guess before reading: plain +.15 (from -.30 to +.40), notch +.20 and not below plain. During fMRI, plain, above outside if the line matters.
- What we will say: both conditions met in the plain version: "the model predicts the response of the visual cortex to a stimulus it was never trained on, from EEG recorded outside the scanner". Met only with the notch: "it does so only when the flicker line is taken out of the EEG first".
  Negative with p < .05: "it gives the wrong sign". Otherwise: "no evidence".
- It counts as a second look, not as the main test, and is always named so.

## A2
`out` minus `on` and `out` minus `off` in the same four regions, plain and notch, same rules as in the protocol.

## A3, search for the reason (exploratory, no claims)
What in the EEG makes the model predict that the cuneus falls during the flicker? Predictions with parts of the features filled with their mean over the recording: below 7 Hz; 7 to 15 Hz; above 15 Hz; and each of the three alone.
And, for the outside EEG, the two eye channels regressed out of all scalp channels before the features: if the result goes away, it came from blinks and eye movements.
