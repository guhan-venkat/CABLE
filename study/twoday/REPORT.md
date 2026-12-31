# A personal calibration made on one day still helps on another day (NATVIEW, 16 people)

Protocol: `PROTOCOL_twoday.md`, locked 2026-12-29 08:31:58 UTC, before any model was fitted on this data (`LOCK.txt`).
All r values: mean of seven fMRI signals, volumes 12 on, runs averaged inside a person, then people. p: two-sided exact sign flip over people. Intervals: 95% t intervals.

## Answer
Yes. With the person's day 1 known (45 minutes on average), the prediction of day 2 rises from r = .329 to r = .355.
The gain is +.026 (interval .012 to .040, p = .0009, 14 of 16 people better). The two days were 2 to 354 days apart.
Another person's day 1 does not help. It makes the prediction worse (-.027), so the gain belongs to the person.
About half of the gain is lost with the day: the same number of minutes from the same day gives +.043, from the other day +.024 (56% of it, interval 35 to 85%).

The predicted size was +.03 or more. The measured size is a little lower; .03 lies inside the interval.
Both conditions that the protocol set for "carries over" are met (`day` above `pop`, `day` above `sham`).

## Main table

| Known besides the population model | Day 2 predicted | Day 1 predicted (reverse) | Both directions |
|---|---|---|---|
| nothing (population model alone), r | .329 | .344 | .336 |
| **the person's other day** | **+.026 (.012 to .040), p .0009, 14 of 16** | +.020 (.003 to .036), p .014, 13 of 16 | +.023 (.009 to .037), p .0005, 15 of 16 |
| the same, Despicable Me clips treated as two films | +.027 (.013 to .041), p .0008 | +.021 (.004 to .038), p .011 | +.024 (.010 to .038), p .0004 |
| another person's other day | -.027 (-.045 to -.008), p .009 | -.034 (-.046 to -.023), p < .0001 | -.030 (-.044 to -.017), p .0001 |
| the person's other day, fMRI turned by half a run | -.080 (-.110 to -.051) | -.075 (-.099 to -.050) | -.077 (-.100 to -.055) |
| the person's other day, without the population model | -.011 (-.044 to .021), p .50 | -.018 (-.050 to .013), p .24 | -.015 (-.043 to .013), p .28 |
| same day, 38 minutes | +.043 (.024 to .062), p < .0001, 16 of 16 | +.034 (.013 to .056), p .003 | +.038 (.021 to .056), p < .0001 |
| other day, the same 38 minutes | +.024 (.011 to .037), p .0007 | +.017 (.000 to .034), p .041 | +.021 (.007 to .034), p .0004 |
| same day minus other day, equal minutes | +.019 (.002 to .035), p .026 | +.017 (.005 to .029), p .008 | +.018 (.005 to .030), p .008 |

Numbers after the first row are differences from the population model on the same runs (last row: from each other). 119 test runs on day 2, 123 on day 1.

Predictions without any EEG are close to nothing. The person's own fMRI course of the matching run of the other day: r = .018 (day 2) and .023 (day 1).
The mean fMRI course of other people in the same run: r = .06 and .09. So neither time in the run nor the film explains the accuracy.

The other day's fMRI needs the population model: with it the same data give +.037 more than without it (.016 to .059, p .0008; reverse +.038, p .0002).

## Minutes, rest, tasks, signals, days
- **Minutes.** First 5 minutes of the other day: +.004 (p .28). 10 minutes: +.010 (interval -.001 to .021, p .049, so borderline). 20 minutes: +.015 (p .014). All, 45 minutes: +.026.
  In the reverse direction 5, 10 and 20 minutes give nothing that can be told from zero (-.003, +.002, +.008). A short calibration is not enough here.
  With the project's newer prior variance (.002, exploratory) short calibrations do slightly worse still: +.000, +.007, +.014 for 5, 10 and 20 minutes on day 2 (none with p < .05), and +.028 for all.
  The looser prior helps the same day (+.043 to +.050) more than the other day (+.024 to +.027, equal minutes). This suggests that a calibration from another day should be trusted less, above all a short one.
- **Rest alone.** Resting runs gain +.044 (.019 to .069, 14 people, p .0005) on day 2, and +.042 (.018 to .066) over both directions, where all 16 people gain.
  One resting run of the other day (9.7 minutes) already gives resting runs +.022 (.005 to .038, 13 people, p .008).
- **Other tasks, day 2.** Films +.021 (.006 to .035, 16 people). Checkerboard +.039 (.000 to .077, 14 people). Inscapes +.032 (-.009 to .074, 13 people, p .11).
  Over both directions: films +.018 (.005 to .030), checkerboard +.026 (-.005 to .057, 15 people), Inscapes +.037 (.008 to .066, 14 people).
- **Same day against other day, by task** (equal minutes, both directions). Films: same day +.036, other day +.015, difference +.020 (.006 to .035, p .008).
  Rest: +.047 and +.037, difference +.010 (-.010 to .031, p .30). For rest this comparison is tilted in favour of the other day: a day has only one resting run,
  so the same-day arm holds no resting run while the other-day arm holds one. The films are the clean comparison, and there more than half of the gain goes with the day.
- **Signals, day 2.** All seven gain: Heschl .032, middle frontal .030, thalamus .030, precuneus .028, cuneus .025, putamen .021, global signal .017.
- **Days between.** No trend: rank correlation -.04 (p .89). Mean gain is .026 for 2 to 7 days (6 people), .031 for 11 to 35 days (6), .019 for 50 to 354 days (4).
  The person with 354 days gained .016. With 16 people only a strong trend (above about .5) could be seen, so a slow fading is not ruled out.
- **The personal part itself is stable.** What the other day adds to the prediction correlates with what the same day adds at r = .47; for another person's day at r = .15 (difference .32, p .0003).

## Could the result be wrong? What was tried
| Check | Result |
|---|---|
| Second count with separate code from the raw predictions of all 12 members | same numbers to the fourth digit; t test p .0011, Wilcoxon p .0008 |
| Leaving out one person at a time | gain between +.022 and +.029. The largest gain is nat08 (+.090); without nat08 +.022 |
| The test day's fMRI replaced by noise (stand-in data) | no prediction of that day changes in any arm except the same-day arm. In that arm a run's own fMRI does not change its own prediction |
| Known runs against the rule (same run, same film, wrong day) | 5,290 pairs looked at, 0 against the rule |
| Prediction scored against another run of the same person and day | r between -.006 and .002 |
| Model trained on fMRI turned by half a run (one member) | r = -.030 on the true fMRI, against .321 for the same member trained normally |
| Head motion and pulse rate regressed out of target and prediction | population .210, gain +.028 (.014 to .042), p .0003 |
| Still volumes only, displacement below .2 mm now and in the three volumes before (exploratory; 13 people, 151 runs) | population .298, gain +.028 (.003 to .052), p .025; both directions +.029 (.005 to .054), p .006 |
| Prior variance of the personal weights: .001 here, .002 in the project's model since 12/29 (exploratory) | with .002: gain +.028 (.010 to .046), p .004, 14 of 16; reverse +.020 (-.0001 to .040), p .046; another person's day -.041. With .004: +.025 (.003 to .047), p .028. All arms with .002: `results/twoday_t2_002.json` |
| Was the population model held back by the lowest penalty of its grid? (exploratory) | no: penalties 100 and 300 are worse than 1,000 in all six folds |

Two things to know from these checks:
1. **About a third of the population accuracy goes with head motion and pulse.** When the person's own displacement and pulse rate are regressed out, the population r falls from .336 to .222
   (both directions). Displacement alone or pulse alone: .270 each. Another person's displacement and pulse change nothing (.336). The personal gain does not depend on it: +.023 before, +.025 after.
   This says nothing against the result here, but it matters for how the population accuracy is described. The breakdown by displacement and pulse is exploratory.
2. The model trained on turned fMRI is slightly below zero on the true fMRI (-.030, interval -.054 to -.006) and slightly above zero on the turned one (+.015). A slow trend over the run would do
   this, because half a run turns its sign. That explanation was not tested.

## Data: what was checked and how
**Inventory.** 392 task runs with BOLD from 22 people, all 64 x 64 x 38, TR 2.1 s. 17 people came on two or more days (nat17 three times). One run has no EEG.
**Left out.** 37 eye-tracker calibrations (too short), 1 run without EEG, 74 runs for motion (above 3 mm, or mean above .5 mm). 280 runs remain (30 hours scored).
nat05 has only 2 usable runs on day 2, so 16 people are tested. The list is `runs.csv`, the counts per person are at the end.

**EEG: raw files, own cleaning.** The released cleaned EEG was compared with ours on 16 resting runs (`results/released_vs_ours.csv`):

| Median (range) of 16 runs | Released | Ours |
|---|---|---|
| Power locked to the heartbeat (1 = none) | 12.9 (4.0 to 54.9) | .5 (.1 to 1.9) |
| Power locked to the volumes (1 = none) | 1.8 (1.0 to 3.6) | .4 (.1 to .8) |
| Share of whole volumes still there | .85 (.59 to .98) | all |
| Channels still there, of 61 | 57.5 (50 to 61) | 61 (bad ones rebuilt) |

The two versions agree in time within 4 to 8 ms, so the released time zero is right. The reason for the raw files is the heartbeat and the missing pieces.

**Volume grid.** Two volumes run before the first trigger and are not saved. In 24 runs triggers are missing; the grid was then counted from the first gradient.
In those runs the gradients end 2.00 volumes after the expected count as in all others, the start marker sits at the usual place, and the triggers that exist fall on the grid.
**Clock.** The EEG flickers 20.6 s after the start marker (nominal 20). The occipital pole follows with the standard delay: shift 0.0 s (interval -.4 to .75 s, 38 runs, `checker_timing.py`).
Each was set against the stimulus alone. After the lock, head movement was used as a second test: the EEG noise follows the displacement of the same run (r = .31), not that of other people (.01), at the expected shift.
**Leftovers, 159 used runs of all tasks.** Power locked to the volumes .79 (1 = none). Slice rate .08 of its neighbours (at most .21) and its double .11 (at most .63), both after a narrow notch. Share of alpha power that comes and goes with the heartbeat: 2.5%, beta 6.3%.
**Against the scanner switched off** (same person, day and checkerboard, medians of 8 runs): power on / off .84 to .97 from 1 to 35 Hz, 1.25 above 37 Hz; maps over the head agree at r .94 to .99 up to 35 Hz.
Single runs scatter more: power .42 to 1.78 below 35 Hz.
**fMRI.** Raw BOLD through the unchanged `fmri2.py`. The alignment was looked at for all 40 person-days and is right; brain overlap .91 to .96. The released fMRI was not examined.

## Doubts and limits
- The two days always have different films and nearly always the same order. "Another day" is also "another film".
- We cannot say what makes a day special: the position of the cap, the state of the person, or the head in the coil.
- Because of motion, nat10, nat17, nat19 and nat20 have only 3 to 5 usable runs on at least one day.
- One run, nat15-scan1-checker, shows no fMRI response to the checkerboard although the EEG flickers. EEG and fMRI belong together (the head movement matches, r = .57). It was kept, because no rule excludes it.
- All p values except the primary one are uncorrected.
- The test was locked with prior variance .001. The project's model has used .002 since 12/29. The conclusions are the same with both, the primary p is .0009 and .004.
- 22 healthy adults, one scanner, one type of cap, eyes open. No patients.
- Breathing was not looked at.
- Facts from the paper (clip times, tasks) were read through a web reader, not in the PDF.

## People
| Person | Days between | Runs used, day 1 / day 2 | Minutes scored, day 1 / day 2 | Mean displacement (mm) | Day 2: population, with day 1 |
|---|---|---|---|---|---|
| nat04 | 11 | 9 of 9 / 9 of 9 | 59 / 60 | .08 | .197, .245 |
| nat06 | 3 | 9 of 9 / 9 of 9 | 59 / 61 | .15 | .259, .305 |
| nat07 | 354 | 9 of 9 / 9 of 9 | 59 / 61 | .14 | .292, .309 |
| nat08 | 35 | 9 of 9 / 9 of 9 | 59 / 61 | .20 | .407, .497 |
| nat10 | 6 | 8 of 9 / 3 of 9 | 49 / 19 | .26 | .296, .333 |
| nat11 | 6 | 9 of 9 / 8 of 9 | 59 / 56 | .28 | .292, .334 |
| nat12 | 63 | 9 of 9 / 9 of 9 | 59 / 61 | .23 | .375, .410 |
| nat13 | 2 | 9 of 9 / 8 of 9 | 59 / 51 | .09 | .254, .251 |
| nat14 | 50 | 7 of 9 / 8 of 9 | 40 / 56 | .14 | .267, .275 |
| nat15 | 22 | 9 of 9 / 9 of 9 | 59 / 61 | .24 | .452, .457 |
| nat16 | 21 | 9 of 9 / 9 of 9 | 59 / 61 | .10 | .419, .396 |
| nat17 | 91 | 4 of 9 / 5 of 9 | 22 / 26 | .14 | .288, .307 |
| nat19 | 2 | 3 of 9 / 5 of 9 | 18 / 39 | .30 | .473, .502 |
| nat20 | 25 | 3 of 9 / 4 of 9 | 17 / 27 | .11 | .254, .280 |
| nat21 | 27 | 9 of 9 / 8 of 9 | 59 / 51 | .14 | .392, .431 |
| nat22 | 7 | 8 of 9 / 7 of 9 | 55 / 46 | .25 | .346, .351 |

Training only: nat01, nat02, nat18 (9 runs each), nat03 (3), nat05 (3 and 2), nat09 (2).

## Files
- Locked: `PROTOCOL_twoday.md`, `LOCK.txt`, `runs_used.json`, `runs.csv`, `nat_eeg.py`, `nat_fmri.py`, `nat_feat.py`, `exclude.py`, `nat_model.py`, `score_twoday.py`, `test_twoday.py`, `frozen/`
  (copies of `../model/cablea.py`, `../model/fill.py` and the EEG cleaning code as they were on 12/29 05:06 UTC). The originals have changed since: the prior variance t2 is now .002 (here .001, as `SPEC.md` said then),
  alertness is read one bin earlier (no role here, every fold picked g = 0), and there are new gap tasks and data loading. The formulas of the personal step are the same.
- Written after the lock: `pairing.py`, `sanity.py`, `explore.py`, `wide_penalty.py`, `still.py`, `prior_check.py`, `tables.py`.
- Results: `results/twoday.json` (every arm, person, signal), `results/twoday_runs.csv` (r of every run and arm), `results/explore.json`, `results/sanity.json`, `results/wide_penalty.json`, `results/still.json`, `results/prior_check.json`, `results/twoday_t2_002.json`,
  `results/checker_timing.json`, `results/pairing.json`, `results/released_vs_ours.csv`, `results/quality_more.csv`, `results/scanner_off.json`.
- On the machine nat only, gone when it ends (12/29, about 22:30 UTC): `/data/nat/cache3` (features and targets of 354 runs, 14 GB), `/data/nat/eeg` (cleaned EEG, 8.7 GB), `/data/nat/fmri` (18 MB), `/data/nat/model` (all predictions, 2.3 GB).
