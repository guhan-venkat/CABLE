# Does a personal calibration still help on another day? NATVIEW, locked protocol

Written before any EEG-fMRI relation, prediction or score on NATVIEW was computed in this work. Time of the lock and checksums: `LOCK.txt`.
What was looked at before the lock: file headers, markers, EEG quality, head motion, alignment images, and the checkerboard response of the EEG alone and of the fMRI alone
(a clock check, `checker_timing.py`). The code was tested on a stand-in set with noise in place of the fMRI. Nothing else.

What we knew before: an older test in this project used the released cleaned EEG and network targets of NATVIEW, one person left out at a time (r about .22 with
band power; head motion alone .19). It never asked about days.

## Question
CABLE predicts seven fMRI signals from EEG. A population model comes from other people. A personal calibration adds the person's own fMRI and EEG.
We ask if a calibration made on one day improves predictions on another day, 2 to 354 days later.

## Data
NATVIEW (Telesford et al. 2023, 10.1038/s41597-023-02458-8): 22 adults, 3 T, TR 2.1 s, 61 scalp channels at 5 kHz, eyes open. 17 people came on two or more days.
Day 1: checkerboard, rest, Inscapes, The Present x 2, Monkey 1 x 2, Despicable Me (English) x 2. Day 2: checkerboard, rest, Inscapes, Monkey 2 x 2, Monkey 5 x 2,
Despicable Me (Hungarian) x 2. The two Despicable Me clips are different excerpts of one film (paper: 1:02:09-1:12:09 and 0:12:12-0:22:12).
nat17 came three times: day 1 is its session 2, day 2 its session 3 (91 days). Its short session 1 is used only when nat17 is a training person.

EEG: cleaned by us from the raw files (`nat_eeg.py`). The released cleaned EEG is not used: see the checks in the report. fMRI: raw BOLD through `../fmri/fmri2.py`,
one T1 per person. Features: 26-channel layout, twelve frozen members. Targets: seven signals after motion regression and a 0.15 Hz low-pass (`../fmri/retarget.py`).

**Left out, by rules that look at neither relation nor score** (`exclude.py`, list in `runs.csv`): the eye-tracker calibration "peer" (43 scored volumes, shorter than the
90-volume noise window of the model); runs without EEG; maximum framewise displacement above 3 mm or mean above 0.5 mm; less than half of the EEG bins usable;
brain mask overlapping the fMRI by less than .85 (Dice). A person is tested if both days keep at least 3 runs and 10 minutes.

## Model
`frozen/cablea.py` and `frozen/fill.py`, unchanged (SPEC.md, sections 1 to 6). Nothing is tuned on NATVIEW except what the model always picks inside its training people (g and the penalty).
Settings of the personal step are those chosen on the 17 development people: prior variance t2 = .001, rho = .3; own data alone: .003.
Six folds of two-day people (sorted, every sixth). Of a left-out person nothing at all is in the population model. People who are not tested are always training people.

## Arms, all for the same test runs
| Name | What is known besides the population model |
|---|---|
| pop | nothing |
| **day** | all usable runs of the person's other day, except runs of the same film or stimulus. Rest with rest is allowed. The two Despicable Me clips count as the same film |
| daylen | as day, but the two Despicable Me clips count as different |
| sham | the other day of another left-out person, same exclusions |
| shift | as day, but the fMRI of every known run is turned by half a run against its EEG |
| own | as day, without the population model |
| same / daym | the other runs of the SAME day / the runs of the other day, both without the same film and with the same number of volumes (every run of the larger set is cut to its first part) |
| rest | the resting run of the other day only (for resting runs) |
| day5, day10, day20 | only the first 5, 10, 20 minutes of `day`, in the order of recording |
| time | no EEG: the person's own fMRI course in the matching run of the other day (rest for rest, Inscapes for Inscapes, checkerboard for checkerboard, films of equal length and place) |
| stim | no EEG: the mean fMRI course of the people outside the fold in the same run |

## Score
Pearson r between prediction and target over volumes 12 on, for every signal; mean of the seven signals; runs averaged inside a person; mean over people (SPEC.md, section 7).

## Primary test
Test runs: day 2. `day` minus `pop`, paired over people, two-sided exact sign flip, p < .05. Prediction of the lead: +.03 or more.

What we will say:
- "A calibration carries over to another day" if `day` minus `pop` is above zero with p < .05 **and** `day` minus `sham` is above zero with p < .05.
- "No sign that it carries over" otherwise. Then we look for the reason with the checks below and say what this test could have seen.

## Secondary, reported whatever they show, p values not corrected
1. Reverse: day 1 predicted from day 2. Both directions together.
2. `same` against `daym`: how much of the gain is the person and how much is the day. Also the ratio of the two gains with a bootstrap interval over people.
3. `day` against `own`, `time` and `stim`.
4. Resting runs alone; Inscapes, checkerboard and films alone.
5. Gain against days between the sessions (rank correlation, permutation p) and the list of people.
6. The seven signals one by one.
7. Gain against minutes of calibration (`day5`, `day10`, `day20`, `day`).
8. Is the personal part itself stable? Correlation over volumes between what `daym` adds to the population prediction and what `same` adds, set against the same number for `sham`.
9. Motion and pulse: the main differences again after framewise displacement and pulse rate (each at 0, 2, 4, 6, 8 volumes before) are regressed out of target and prediction, run by run.

## Checks that the test can work
1. The population model is above zero.
2. Same-day calibration helps here.
3. Predictions scored against the fMRI of another run of the same person and day give about zero.
4. `shift` gives no gain. The population model trained on fMRI turned by half a run (one member) gives about zero.
5. Leak tests (`test_twoday.py`): the test run's own fMRI cannot change any prediction of it.

## Known limits, stated before the result
- Training people saw the same films as the test person, so part of `pop` may be film-locked. This is the same for all arms. `stim` shows its size.
- The two days have different films and always the same order (except nat17), so "another day" is also "another film".
- 16 people. If the true gain is .03 and people differ by SD .03, the chance to find it is about 96%; with SD .05 it is about 61%.
- The motion rule takes out about a fifth of the runs, most of them in seven people. For some of them the known day is short (see `runs.csv`).
