# Checks before a network is trained on an export

An export is the folder that the authors' code of NeuroBOLT and UnEBOLT reads: `EEG/{scan}_eeg.set` and
`fMRI_difumo/{scan}_difumo64_roi.pkl`, with scan names like `sub01-scan01`.

These networks know a channel by its place and a volume by its trigger. A wrong export gives no error. The network just
scores lower, and our comparison is no longer fair. So every new export passes this list before any training.
EEG and fMRI are each looked at alone, so the list may be run on locked data.

## 1. Run the two scripts

On hub, at most six threads. A 10-minute scan takes about 8 s. `--of 3 --part 0`, `1`, `2` share the work between three processes.

```
P=/data/audit/rivals/vnb/bin/python        # NeuroBOLT's environment (mne 1.4.2)
U=/data/audit/rivals/vun/bin/python        # UnEBOLT's environment (mne 1.3.1)

# the export (TR 2.1 for NeuroBOLT data and ds003768, 2.0 for ds000116)
$P export_check.py run FOLDER 2.1 OUT.jsonl --folds FOLDS.json \
     --eeg '.../sub-{s:02d}_run-{r}.npz' --fmri '.../sub-{s:02d}-run{r}.npz'
$P export_check.py report OUT.jsonl

# the timing, from file to score, with made-up recordings whose answer is known
$P timing_test.py nb SCRATCH_FOLDER
RUNNER=folder_of_une_prep_and_une_run $U timing_test.py un SCRATCH_FOLDER
```

- [ ] The report ends with `VERDICT PASS`. `STOP` means no training. `look` means: look at the run, and write down here why it stays.
- [ ] `--eeg` and `--fmri` were given. Without them the report says `NOT COMPLETE`.
- [ ] Both timing tests end with `VERDICT PASS`. Run them again after any change to `une_prep.py` or `une_run.py`.

## 2. What the report tests

The last two columns are the exports used until 28 December. They show what the rules find.

| Rule | Authors' files (29) | ds003768, old (64) | ds000116, old (101) |
|---|---|---|---|
| The authors' loader reads the file | ok | ok | ok |
| File at 250 Hz | ok | ok | ok |
| After the loader: 26 channels, right names, right order | ok | ok | ok |
| One trigger per fMRI row, TR apart, first at 0 s | ok | ok | ok |
| Windows from volume 8 to the last volume, no gap | 567 a run | 278 a run | 162 a run |
| 64 region names in the authors' order, cleaned global signal present | ok | ok | ok |
| No missing or constant values | ok | ok | ok |
| EEG in the file equals our stored array, lag 0 | not ours | ok | ok |
| fMRI rows equal the region series (each checked against its own old series) | not ours | ok | ok |
| Clean ends: the first four and last two windows at most 1.3 times their clean version | 1.25 at worst | **STOP**, 64 runs | **STOP**, 52 runs |
| No dead or wild channel: SD .1 to 5 times the run's median | .23 to 2.0 | **STOP**, 7 runs | ok |
| Units: median size 3 to 40 uV | 5.9 to 11.9 | 7.0 to 26.7 | 5.0 to 21.8 |
| Same number of windows in every run | ok | ok | ok |
| Look: 99.9% of samples below 300 uV | 55 to 296 | 4 runs above | ok |
| Look: windows with a sample beyond 500 uV, at most 12% | 0 to 11.8% | 12 runs above, up to 80% | 2 runs above, up to 28% |
| Look: power 45 to 70 Hz at most .38 of 13 to 30 Hz | .05 to .38 | 54 runs above | ok |

The ends in detail, window size over its clean version:

| | volume 8 (trained on, not scored) | volume 9 (same) | last volume (scored) |
|---|---|---|---|
| ds003768 | 6.0 (median), 27 at worst, above 1.3 in 64 of 64 runs | above 1.3 in 5 runs | 2.2 (median), 9.1 at worst, above 1.3 in 56 of 64 runs |
| ds000116 | 1.3 (median), 4.0 at worst, above 1.3 in 52 of 101 runs | none | none |

All other windows are untouched (volumes 10 to the last but one differ by 6% at most). On ds000116 the dirt is the first 0.4 s only.
It never reaches a scored window. Overwrite those 0.4 s with their neighbour played backwards, or accept it and say so here.

UnEBOLT cuts its validation set into equal pieces, one per run. That is why every run must have the same number of windows.

"Clean version" of a window: the same window after the first and last two volumes of the file were replaced by their
neighbours played backwards. The ratio is loudness as exported over loudness of the clean version, after the loader's filter.

## 3. What the scripts cannot see. Tick by hand

- [ ] **The EEG is the repaired one.** In the old ds003768 export the scanner noise was never removed from the first and last
  volume. The dirt runs over the first 2.6 s and the last 2.6 s, so it also reaches 0.5 s into the last window that is scored.
- [ ] **The fMRI is the corrected one.** `retarget.py` writes corrected targets to `cache3` and `targets`, not to these pickles.
  Old and corrected targets agree with r = .88 only (ds003768, median run, seven signals; lowest run .73).
  A network trained on old pickles and scored next to CABLE on new targets would lose for that reason alone. This holds for
  NeuroBOLT too: its saved runs inside ds003768 and ds000116 learned the old targets, and `corrected.py` has no NeuroBOLT arm.
- [ ] **The scripts read the new folder.** `une_prep.py` (`ROOT`) and `simple.py` (`SETS`) have the old export folders written into them.
- [ ] **No old files are reused.** `une_prep.py` skips a scan if `/data/arr/{set}/{scan}.npz` exists. `simple.py` skips it if
  `/data/bench/morlet/{set}/{scan}.npz` exists. On 28 December hub already held Morlet power of all 64 ds003768 and 101 ds000116
  runs, made from the old EEG. UnEBOLT's own `cache/` folder does the same (our runner does not use it). Give every version of the
  export new folder names.
- [ ] **Every model gets the same version**: same runs, same EEG, same targets, same training people, same scored volumes. If a run
  or a volume is left out for one model, it is left out for all. Mind the defaults: `simple.py` fits on training and validation people
  unless `--train-only` is given. In `corrected.py`, `cable` uses both groups and `cable_like` only the training people.
- [ ] **All runs of the fold file are there** (`--folds` tests it). `sub09-scan02` of ds003768 and `sub04-scan02` of ds000116 are left
  over from an earlier version without the six dummy channels. Both loaders refuse them. No fold uses them.
- [ ] **TR is passed on**: NeuroBOLT needs `--TR 2.0` for ds000116, its default is 2.1. `une_prep.py` sets it by the name of the set.
- [ ] **The EEG has the reference the network was trained on.** NeuroBOLT data (their paper, section on the data) and ds003768
  (`EEGReference` in its json) are recorded against FCz. ds000116 is on the mean of the two mastoids (`rerefmap` in its authors'
  `shortestpath.m`). Training and testing inside one set is fine. Training on one set and testing on the other is not. Measured with
  MEL's network on the 17 development people, NeuroBOLT data moved to the mean of TP9 and TP10: a mastoid-like reference at test time
  costs .071 in r (95% interval .043 to .100). With an interpolated FCz subtracted from every channel the loss is .005 (-.004 to .014).
  So for tests across sets, export ds000116 a second time: interpolate FCz with spherical splines from all 34 electrodes, subtract it
  from every channel, and give that version to every model.
- [ ] **Dead channels are listed and rebuilt before the export**, in one step for all models. The old ds003768 export has a dead T8 in six
  runs (sub03 both, sub07 first, sub18 both, sub19 first) and a wild TP10 in sub02 first (SD 95 uV).
- [ ] **Nothing is written into the evidence folders.** `une_prep.py` puts two links into the export folder it reads. Point it at a copy.

## 4. After training, before anything is scored

- [ ] The targets saved with the predictions equal our own (low-pass .15 Hz, fifth order, both ways, 95% scaling), lag 0,
  largest difference below 1e-6. NeuroBOLT's registered runs passed: 1.2e-7 over 2,653 scan and region pairs.
- [ ] Predictions per scan = volumes minus 8 (567, 278, 162).
- [ ] Scoring starts at volume 12, the fifth prediction.
- [ ] The run keeps the predictions of **all** outputs at every epoch. `une_run.py` keeps six regions per epoch when it is run with 64
  outputs, and six regions score about .03 higher than 64. The two must not be compared.
- [ ] The epoch was chosen on the validation people only.
- [ ] The seed is written down. UnEBOLT draws its batch order with Python's `random`. Its authors do not seed it, `une_run.py` does.
  On the released split the validation loss is flat after epoch 5, and r on the validation people (six regions) varies over the later
  epochs with an SD of .012. One run says little.

## 5. Why the scripts can be trusted

- The authors' 29 files break no rule.
- 13 copies of one authors' file, each with one planted fault, are all caught by the rule meant for them. The untouched copy breaks none
  (`test_export_check.py SCRATCH_FOLDER 3`, NeuroBOLT's environment).
- The timing test gives r = 1.000 at lag 0 for both networks and both TRs, and .82 when predictions are one volume off.
  Volumes 8 to 11 can be spoiled without changing the score, volume 12 cannot.
- `une_prep.py` gives the same training examples as UnEBOLT's own data builder: three development scans, EEG within 3e-5 uV, all 64 targets
  within 1.1e-7, same volumes.
- Not covered: an error that is already in the stored arrays, such as triggers that are late against the scanner. That belongs to the
  tests of the EEG cleaning.
