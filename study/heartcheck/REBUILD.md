# Rebuild of the heart input and the joint model from the text of the paper

**Result: holds, with changes to the text.** My own model, written from `methods.tex`, gives +.061 in the 43 people, 42 up. The project's gives +.063, 42 up. The pooled test is right.
The text leaves out details that a rebuild needs. One sentence of the version of 15:08 was wrong: the heart had been compared with the fMRI of the five NeuroBOLT people before. It was corrected at 15:59, and I confirm the correction.

## Order of work (29 December, UTC)
14:57 unclear points and expectations written (`BEFORE.txt`). 15:02 model code finished (`hc_core.py`, not changed since). 15:13 to 15:24 predictions for the five and for UCL saved with checksums. 15:25 project code for the heart opened.
Limits: I knew the claimed numbers from the task. The EEG part rests on the saved features, the project's specification and, for the file layout, a `cablea.py` from before the heart was added. NATVIEW ran after I had read the code, with the same `hc_core.py`, g = 0 and the project's folds.

## Numbers (r, mean over people)
| Test | EEG, both | with heart: mine | theirs | my gain [95%] | up | agreement of predictions, mean (lowest scan) | expected |
|---|---|---|---|---|---|---|---|
| Five NeuroBOLT, 12 members | .574 | .608 | .610 | +.034 [.009, .059] | 5/5 | .997 (.996) | above .97, +.02 to +.05 |
| same, my own beats | .574 | .610 | .610 | +.036 [.017, .054] | 5/5 | .987 (.976) | |
| UCL, 12 members | .250 | .322 | .324 | +.073 [.045, .100] | 16/16 | .996 (.991) | above .95, +.05 to +.09 |
| same, my own beats | .250 | .317 | .324 | +.067 [.039, .096] | 16/16 | .969 (.868) | |
| UCL, first member only | .250 | .320 | .324 | +.070 [.045, .096] | 16/16 | .971 (.934) | above .90 |
| NATVIEW, first member | .330 | .389 | .391 | +.059 [.036, .082] | 21/22 | .996 (.978) | none written |

**Heart alone, mine / theirs** (expected within .02): NeuroBOLT 22 people .326 / .328, ds003768 .320 / .320, NATVIEW .325 / .327, UCL .262 / .263. With my own beats .315, .310, not run, .250.
**Heart of another person:** five .499 (theirs .494), UCL .172 (.166). Worse than no heart in all 21.
**Pooled test, saved predictions, my scoring** (expected equal to the third digit, and it is): +.0633 [.0481, .0785], 42/43, p .00001. This is the smallest p that 100,000 draws can give; the t test gives 2e-10. Another person's heart is worse in 43/43. UCL alone: +.075 [.048, .101], 16/16, exact p .00003.
**No later beats:** 303 cut tests (beats after a volume removed) change nothing before the cut, given the beat times.

## Why my numbers differ from theirs
Three definitions, switched one at a time. The weight of the starting spread (75 grid points in the code, I took 1,000 as for the EEG) explains almost all: agreement .9997 after this switch alone. The others are the rule for few beats and how the starting spread is computed. With all three the agreement is 1.000000 in both sets. On the model, text and code agree as far as the text goes.

## What the text does not say (answer from the code)
1. Four beat *intervals*; rate = 60 / their mean. 5 ms are added to the spread before the logarithm.
2. With fewer than four intervals in 12 s both numbers keep their last value.
3. Starting spread: root of the mean variance within training scans, weight 75 grid points (one minute). Clipped at 3.
4. One h for all members and signals. It was 100, the largest value offered, in all ten test splits. The inner score moves by less than .002 from 10 to 100.
5. Heart alone: lambda 1 to 3,000. The smallest was picked in every split.
6. Where the beats come from. In ds003768 and NATVIEW they were found with the help of the EEG, so "has seen no EEG" is not strictly true there.
7. Who is trained on whom. NATVIEW: other people of the same set, eight folds, first member only.
8. The "other person" is the next one in the list, with the same weights. The text of 15:59 describes only a control with weights fitted again. The result "worse in all 43" belongs to the one with the same weights.
9. EEG part: components are multiplied by their relative size, lag functions by the root of their eigenvalue, covariances are weighted down. Following the text word for word gives .557 -> .601 for the first member, not .572 -> .607. The heart's gain stays (+.033 to +.044 in five versions).
10. Targets and regressors are centred within the scan. g and lambda are one pair for everything.

## The five NeuroBOLT people were not new to the heart
The text of 15:08 said that the heart had never been compared with their fMRI. The project's control of 14 December (`experiments/bridge009/results/rev2`, section D) scored an ECG-only model (rate, variability, R-wave size) in all 22 NeuroBOLT people. I scored its saved predictions again: .188 in the 22, **.332 in the five, all above zero**. With eye and muscle channels it had raised CABLE in 5 of 5 (+.010, from their file). The text of 15:59 and log 43 now say so. `REFUTE.md` found the same independently.
For UCL I found no earlier comparison. UCL alone is enough to carry the claim.
Why did the ECG add so little then? I expected the way of joining to be the reason. That was wrong: in my estimator (first member) the old numbers give +.013, the new two +.036. The difference lies in the beats and in how the numbers are formed. I did not separate these.

## Side findings
- Saved beats of `sub02-scan01` (a training person) are wrong: 1,089 beats, the release marks 953, I find 962. With my beats the heart alone goes from .12 to .22 there. My finder is worse than theirs in `sub19-scan02` and `sub22`. The claim does not change.
- In 13 of 29 NeuroBOLT and 6 of 16 UCL scans the saved time lies 0.1 to 0.23 s after the wave that the release (NeuroBOLT) or I (UCL) mark. These beats count later than the text says, which is the safe side.
- `PROTOCOL.md` log 17 says 70 training people for UCL. It is 54; 70 counts the test people too.

**Not done:** my own beats on NATVIEW, the choice of g there, a beat finder that sees only the past, the networks with the heart.
**Files:** all numbers per person in `results/rebuild.json`. Rebuilt from `methods.tex` as read before 14:57 UTC. Corrections checked against 15:59 UTC (sha256 1784b49d).
