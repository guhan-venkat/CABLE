# Does CABLE work on EEG recorded outside the scanner?

NATVIEW, flickering checkerboard, 21 people. Protocol: `PROTOCOL_outside.md`, locked 2026-12-29 09:35:34 UTC, before any prediction was compared with fMRI (`LOCK.txt`).
Three addenda followed, each locked before the test it describes was read.

How to read the numbers. r: Pearson, volumes 12 to 97, prediction against the person's real fMRI of **another day** (people with one usable day: their only run), averaged inside a person, then over people.
Brackets: 95% t interval over people. p: two-sided sign flip over people. Broken-link p: share of 1,000 models, trained on fMRI turned against its EEG, whose group mean is at least as far from zero.

## Read this first (added after the review)
An independent review (`REVIEW.md`) could not refute the main number, and it changes what the number means. People blink about 21 times a minute in the rest blocks and 9 times during the flicker. Four eye signals alone predict the cuneus as well as the EEG does (outside r +.120 against +.111), and with only the blinks moved by half a cycle the result is gone (-.016). Trained and tested without blinks CABLE keeps +.087 (p .019, broken-link p .034), without any eye signal +.072 (p .022, broken-link p .084; the second condition of the protocol is missed). In the flicker arm the timetable alone (+.529) does better than the EEG (+.417).
So nothing here shows that brain rhythms measured outside the scanner carry the prediction. The paper gives the result among its limits, with the eye result beside it, and neither title nor abstract mentions it.
The lock of this test is shown by the checksums in `LOCK.txt` and by file times only; it was not committed to git before the scores.

## Answer
**Yes, for a response that is locked to the stimulus. We see no certain loss from inside to outside; a small one is not excluded for the main model. What decides here is the data it was trained on, much more than the place of the recording.**

1. **Main test, passed.** Trained only on rest and films, recorded during fMRI, in other people, the model predicts the cuneus signal from EEG recorded outside: r = +.111 (.023 to .198), p .016, broken-link p .007.
   The effect is small, less than half of what was expected (+.25).
2. The same model does the same on EEG from inside: scanner off +.119, during fMRI +.116. Outside minus during fMRI: +.006 (-.078 to .090, 15 people). No difference seen, but the interval is too wide to say "as good as inside".
3. The cuneus answers only weakly to the flicker (rank 30 of 64 regions). The flicker drives four other visual regions, and there we see no prediction by this model, neither from outside EEG (+.016) nor from EEG during fMRI (+.032).
4. **Trained on the other people's flicker runs instead** (36 runs, all recorded during fMRI), the model predicts these four regions from outside EEG with r = +.417 (.344 to .490), above zero in 21 of 21 people.
   EEG during fMRI gives the same: +.417. Difference -.005 (-.044 to .033, 15 people). The whole interval lies within .05, so here the rule of the protocol allows "as good as inside". This arm was planned after the main result: exploratory.
   The more flicker in the training, the better, outside and inside alike: none +.016, 6% of the volumes +.134, all of them +.417.
   (The +.134 is not evidence when taken alone: broken-link p .081.) By the protocol, a gain from flicker training is a learned response to this task, not a better general link between EEG and fMRI.
5. Nothing personal was shown. Another person's outside EEG does as well as the own one.

## Numbers

Four visual regions: occipital pole, inferior occipital gyrus, posterior calcarine cortex, descending occipital gyrus (mean of the four r). They were chosen from the real fMRI alone: the only regions with t above 5.4 for the flicker.

| Training (other people, EEG during fMRI) | Signal | Outside, 21 people | Scanner off, 21 | During fMRI, 15 | Outside minus during fMRI |
|---|---|---|---|---|---|
| **rest and films** (244 runs) | **cuneus, main test** | **+.111 (.023 to .198)** | +.119 (.045 to .193) | +.116 (.022 to .210) | +.006 (-.078 to .090) |
| | p; broken-link p | .016; .007 | .004; .004 | .015; .004 | |
| | mean of seven signals | +.013 (-.039 to .065) | +.035 (-.011 to .080) | +.048 (-.007 to .103) | -.026 (-.090 to .037) |
| | p; broken-link p | .62; .57 | .13; .11 | .08; .03 | |
| | four visual regions | +.016 (-.059 to .091) | +.008 (-.060 to .076) | +.032 (-.060 to .124) | -.043 (-.124 to .039) |
| | p; broken-link p | .67; .85 | .81; .90 | .46; .60 | |
| the same, 12 Hz line taken out of the EEG | cuneus | +.115 (.026 to .205) | +.125 (.048 to .202) | +.118 (.020 to .217) | +.004 (-.076 to .085) |
| | four visual regions | +.112 (.034 to .190) | +.080 (.005 to .154) | +.101 (.003 to .199) | -.012 (-.089 to .065) |
| | p; broken-link p | .008; .051 | .037; .12 | .046; .06 | |
| all runs (280, flicker is 6% of the volumes) | cuneus | +.115 (.025 to .205) | +.125 (.050 to .199) | +.120 (.022 to .217) | +.009 (-.074 to .091) |
| | four visual regions | +.134 (.060 to .208) | +.104 (.028 to .180) | +.124 (.031 to .217) | -.019 (-.092 to .054) |
| | p; broken-link p | .001; .081 | .010; .088 | .014; .035 | |
| the same, 12 Hz line taken out of the EEG | four visual regions | +.166 (.088 to .244) | +.132 (.052 to .212) | +.154 (.056 to .251) | -.012 (-.083 to .059) |
| | p; broken-link p | .0003; .004 | .003; .010 | .006; .002 | |
| **flicker runs only** (36 runs) | **four visual regions** | **+.417 (.344 to .490)** | +.377 (.289 to .465) | +.417 (.319 to .514) | **-.005 (-.044 to .033)** |
| | p; broken-link p | < .0001; .001 | < .0001; .001 | .0001; .001 | |
| | cuneus | +.131 (.029 to .232) | +.129 (.045 to .212) | +.130 (.011 to .249) | |
| the same, 12 Hz line taken out of the EEG | four visual regions | +.301 (.229 to .373) | +.295 (.211 to .379) | +.321 (.227 to .415) | -.029 (-.079 to .020) |

What is possible without any EEG:

| | Cuneus | Mean of seven | Four visual regions |
|---|---|---|---|
| Real fMRI, one day against the other (15 people) | .235 (.173 to .297) | .077 (.035 to .120) | .428 (.352 to .503) |
| Mean fMRI course of the other people | .282 | .130 | .555 |
| Flicker blocks convolved with the usual response | -.122 | -.049 | .529 |

For comparison, EEG during fMRI against its own simultaneous fMRI, where spontaneous changes count too: cuneus .386, mean of seven .268 (21 people).

Expected before the lock and found: cuneus +.25, found +.11. Mean of seven +.10, found +.01, no evidence. Outside against inside within .05, not shown for the main model.

**All 64 regions** (`allpairs.py`, added last), mean r over the regions:

| Training | Outside, 21 people | During fMRI, 15 | Outside minus during fMRI |
|---|---|---|---|
| rest and films | +.009 (-.032 to .050) | +.038 (-.005 to .080) | -.029 (-.081 to .022) |
| flicker runs only | +.077 (.044 to .111) | +.095 (.049 to .141) | -.009 (-.048 to .030) |

Real fMRI of one day against the other gives .097 (.059 to .136). So .417 is the best case: the four visual regions were chosen because they answer most to the flicker.
No single region differs between outside and inside after correction for 64 regions, in any arm. But in the main arm all averages lean the same way (cuneus apart), so a small loss outside is not excluded.
The thalamus is the clearest candidate: +.087 (.011 to .163) during fMRI, -.001 (-.063 to .060) outside, difference -.063 (-.147 to .022), 15 people.

## Why the cuneus works and the visual regions do not
1. **The model reads slow rhythms.** Power below 7 Hz falls during the flicker and comes back when it stops, in all three kinds of EEG. With only these bands left the outside cuneus stays at +.124 (.026 to .222).
   Without them it drops to +.059 (-.006 to .125) and the predicted fall is gone. The bands from 7 to 15 Hz can be taken away without any loss (+.111).
2. **The link in the training data decides.** r between power below 7 Hz (convolved with the usual response) and the real simultaneous fMRI, EEG during fMRI, no model involved:

   | | Rest (32 runs, 19 people) | Films (212 runs, 22 people) | Flicker (36 runs, 21 people) |
   |---|---|---|---|
   | Cuneus | +.077 (.003 to .152) | +.067 (.022 to .111) | +.072 (-.007 to .151) |
   | Four visual regions | +.028 (-.034 to .091) | +.021 (-.026 to .068) | -.161 (-.237 to -.086) |

   The link of the cuneus is the same in all three, so it carries over. The link of the visual regions exists only during the flicker (minus rest: -.198, -.302 to -.093, p .0002).
   A model trained on rest and films cannot know it. The outside EEG does carry it: the same power against the fMRI of another day gives -.207 outside, -.160 with the scanner off, -.188 during fMRI.
3. **The known danger is real.** The 12 Hz line of the flicker pulls the visual regions the wrong way. Taking it out raises r there by .096 outside (.063 to .129, 20 of 21 people), .072 with the scanner off and .069 during fMRI.
   In the cuneus it changes nothing.

## Outside against inside, without the noise of the fMRI
The predictions can also be compared with each other and with the flicker itself. This is more sensitive, because no fMRI of the test person is involved.
- Model trained on rest and films: the mean predicted cuneus course over the cycle is the same from outside EEG and from EEG during fMRI (r = .95). So is the predicted map over 64 regions (r = .97; models with a broken link: .82).
- Model trained on flicker runs: the prediction follows the flicker more cleanly from outside EEG (r = .759) than from EEG during fMRI (.624). Difference +.135 (.053 to .217), 18 of 21 people, p .0004.
  With the 12 Hz line taken out: +.106 (.017 to .194). So the EEG in the running scanner is the weaker one here.

## Map over the 64 regions (secondary test, model trained on rest and films, outside EEG)
- As it is: r = .24 between the real and the predicted group map, broken-link p .41. Person by person +.116 (-.013 to .245). **Not passed.** The model misses the three regions with the largest response: it predicts +.03, .00 and -.06 there, on a scale that runs from -.08 to +.11.
  Without the four visual regions the other 60 give r = .54, broken-link p .013 (looked at afterwards).
- 12 Hz line taken out: r = .54, broken-link p .024. Person by person +.304 (.180 to .427), broken-link p .002. This is outcome 5 of the protocol: the plain version fails, the control named beforehand works.
- The other null of the protocol, the predicted course turned by a part of a cycle, gives p .36 and .23. It mostly tests the sign, as the protocol says.
- Real map, one day against the other: r = .65 (.56 to .74).

## Controls of the main result
| Control | Outside EEG, cuneus |
|---|---|
| Prediction turned by random numbers of volumes (20,000 draws) | p .0008; the best shift is 0 volumes |
| Prediction moved by 1, 2, 3 whole cycles; by half a cycle | +.115, +.159, +.090; -.088. So it is the flicker, not a drift over the run |
| Straight line or cubic taken out of prediction and fMRI | +.112, +.113 |
| The person's resting EEG in place of the flicker EEG, scored on the same fMRI (18 people; added last) | +.010 (-.057 to .076). Flicker EEG minus resting EEG in the same people: +.116 (-.002 to .234), p .055, so not quite certain. This arm never saw the timetable of the flicker |
| The same for the arm trained on flicker runs, four visual regions | +.048 (-.029 to .124). Flicker EEG minus resting EEG: +.398 (.286 to .509), 18 of 18 people. So this arm reads the EEG and not the timetable of the run. The same code gives the stored predictions when it gets the flicker EEG |
| Another person's outside EEG, seen by the same model | +.114 (.047 to .180). Own minus another's -.003 (-.077 to .072) |
| Every band that touches 9 to 15 Hz filled with its mean | +.115 (.025 to .204) |
| Both eye channels regressed out of all EEG channels (exploratory) | +.077 (.012 to .143), p .023; scanner off +.092 (.017 to .167). Part of the result goes, most of it stays. The eye channels also pick up brain signals |
| Plain rule: power at 8 to 11 Hz over the occipital cortex, sign turned | +.004 (-.070 to .077); in the four visual regions +.087 (-.007 to .181) |
| Each of the 12 members alone | +.085 to +.115 |
| One person left out at a time | +.094 to +.127. Without nat09, who has the worst EEG: +.109 |
| Second count with separate code, targets from the two-day work | same to the fourth digit; Wilcoxon p .026. The flicker arm was recounted the same way |

People: in 13 the real cuneus signal goes down with the stimulus course (negative slope), and there r = +.193 (.078 to .308). In 8 it goes up, r = -.023 (-.110 to .064). The model predicts the fall that most people share. Median over the 21 people: +.074, 14 above zero.

## Checks of the data
- Download: 714 files, 28 GB, all checksums right. All 80 recordings have complete markers; blocks last 20 s.
- Time zero, recording by recording (`timezero.py`, added last): a block of 20 s fitted to the 12 Hz response starts 0.3 s after the marker outside, 0.2 s with the scanner off, 0.3 s during fMRI (medians).
  This can only be measured where the response is clear: 37 of 39, 20 of 40 and 20 of 40 recordings. All of them start between -0.1 and +1.2 s. Same person and day, outside minus during fMRI: median 0.0 s, largest 0.8 s (20 pairs). A volume lasts 2.1 s.
  In the other half of the inside recordings the response is too weak to be timed, and time zero rests on the markers alone.
- The protocol gives 0.7, 0.9 and 0.8 s. Those are read from the mean course over all recordings, at half height.
  The field `onset` in `results/eeg_check.json` must not be used for single recordings: where the response is weak, noise passes half height first (medians of -1.0 and -1.1 s inside).
- The code gives exactly the feature files of the two-day work for three inside runs. All 238 feature files are finite where they should be.
- Dead channels: none left after repair. Three or more bad channels in 4 outside, 5 scanner-off and 6 inside recordings (`results/eeg_check.json`).
- Spectra, flicker minus rest, log power, mean over recordings, outside / scanner off / during fMRI: 4 to 7 Hz -.41 / -.22 / -.27; 8 to 11 Hz -.32 / -.28 / -.18; 11 to 13 Hz +.59 / +.12 / +.19. The 12 Hz line stands 34, 5.5 and 5.7 times above its neighbours (medians).
- No person is in training and test of the same fold, in any arm. No checkerboard run is in the main arm. The recordings to predict carry no fMRI.
- The model written as weights gives the predictions of the fitted model (largest difference .0000006).
- Before the lock the whole chain ran on noise in place of all fMRI: outside cuneus +.015, p .69.

## Doubts and limits
- Only the part of the signal that is locked to the stimulus was tested, in one task with a strong stimulus. **Nothing here says that the model follows spontaneous changes, rest or sleep outside the scanner.** These data cannot test it.
- The cuneus was a poor choice for the main test. On average it falls a little during the flicker (-.42 SD units, -.76 to -.08, late flicker minus late rest), but the sign differs between people, and its largest change is a rebound 4 to 6 s after the flicker stops.
- The model trained on flicker runs mostly reads from the EEG when the flicker is on. Its prediction follows the stimulus course with r = .75.
  With that course regressed out of prediction and fMRI, nothing certain is left outside (+.042, -.024 to .108); during fMRI a little (+.083, .025 to .142). Who knows the stimulus does not need the EEG.
- "As good as inside" holds for one comparison: plain version, four visual regions, 15 people. Against the scanner-off EEG (+.040, -.025 to .105) and with the 12 Hz line out (-.029, -.079 to .020) the intervals are wider than .05.
- The order was always outside, scanner off, during fMRI. Tiredness or habit may favour the outside recording. The screens differ too.
- All p values except the one of the main test are uncorrected. Over all 64 regions, none passes a correction for 64 tests in the main arm with outside EEG.
- Every fold of the first two arms picked the smallest penalty of the grid (1,000) and no weight on alertness; the arm trained on flicker runs picked 3,000 in five folds and 1,000 in one. The two-day work found smaller penalties no better on these data (seen after the lock).
- The third arm (model trained on the NeuroBOLT people) was not run: its features are not on the machine.

## What can be written
- "Trained only on EEG recorded during fMRI, in other people at rest and watching films, the model predicts the cuneus response to a flickering checkerboard from EEG recorded outside the scanner (r = .11, 21 people, p = .016; p = .007 against models with a broken EEG-fMRI link)."
- "When it is trained on other people's checkerboard runs, it predicts the response of the visual cortex equally well from EEG recorded outside and during fMRI (r = .42 and .42; difference -.005, 95% interval -.044 to .033, 15 people; exploratory)."
- Both need the limit: a response locked to the stimulus and shared by all people. Not to be written: "works outside the scanner" without it, "first", or anything about single people or rest.

## After the lock
- `ADDENDUM_outside.md` (13:26 UTC): written after the cuneus result, before any prediction for other regions existed. Tests in the four visual regions, search for reasons.
- `ADDENDUM2_outside.md` (15:06 UTC): what to expect of the second arm in the four regions, before it had any prediction. Read: +.134, sign flip p .001, but broken-link p .081, so one of the two conditions is not met. With the 12 Hz line out both are met.
- `ADDENDUM3_outside.md` (15:16 UTC): the arm trained on flicker runs only, before it was run.
- My guesses in the addenda were often wrong. Four regions, outside: main arm +.15 (found +.016), second arm +.25 (found +.134), flicker arm +.30 (found +.417).
- Written after the lock: `export.py`, `explore.py`, `explore_score.py`, `null_regions.py`, `score_regions.py`, `all_regions.py`, `chk_model.py`, `after.py` to `after5.py`, `slow.py`, `coupling.py`, `real_response.py`, `restcheck.py`, `timezero.py`, `allpairs.py`, `recount.py`, `recount_chk.py`, `fig1.py`, `fig2.py`, `pack.py`.
  `fig1.py` is the locked `fig.py` with another layout, same numbers. No locked file was changed.
- The resting EEG control, the timing of single recordings and the comparison in all 64 regions are in no addendum. They were added when all other results were known.
- One count of mine was unfair at first and was corrected: the comparison of how cleanly the prediction follows the flicker had included inside runs that the motion rule takes out (+.163 with them, +.135 without).

## Prior work

Question asked: has anyone compared fMRI predicted from EEG recorded outside a scanner with real fMRI of the same people or the same task, as a time course or a map?
Ten web searches, plus Europe PMC, Crossref, arXiv and NCBI. Every DOI below was resolved at Crossref or Europe PMC, every arXiv number at arXiv.

**Yes, once, very recently. So we cannot say "first".**

1. NEST, model NESTOR (arXiv 2612.18127, 11 December 2026; read in full). EEG and fMRI of the same children and youths (Healthy Brain Network, 904 and 963 people), recorded on separate visits during the same films and lined up by film time.
   Deep network with structural MRI, unseen people: mean r over 64 regions .33 and .31, trained on one film and tested on the other .29.
   Differences: it is trained on EEG recorded outside; our model is trained only inside and moved outside without change. It has no inside recording of the same person to compare with, and no broken-link null.
2. The data paper itself (Telesford et al. 2023, 10.1038/s41597-023-02458-8, Fig. 8). 11 to 13 Hz amplitude at Oz, averaged over people, convolved with a standard response, used as a regressor in everybody's checkerboard fMRI.
   It gives the same occipital map as the block design. This is the flicker itself, no trained model, and the paper does not say which of the three recordings was used.
3. Whittingstall et al. 2010 (10.1016/j.mri.2010.03.042). fMRI and EEG of the same 7 people one after the other during film pieces; transfer function from the V1 EEG source to BOLD. No model for new people.
4. Haufe et al. 2018 (10.1016/j.neuroimage.2018.06.016). One film clip, different groups for EEG (45), fMRI (11) and ECoG (5); correlation of group courses. No prediction for a person.
   Zumer et al. 2010 (10.1016/j.neuroimage.2009.09.020) did the same kind of thing with MEG and 7 T fMRI for visual gratings.
5. EEG finger-print work (Hendler's group). Models of the amygdala (10.1016/j.neuroimage.2013.11.004, 10.1016/j.biopsych.2015.12.024, 10.1038/s41562-018-0484-3, 10.1371/journal.pone.0154968), the inferior frontal gyrus (10.1016/j.neuroimage.2022.119822)
   and the ventral striatum (10.1016/j.neuroimage.2023.120183). Trained and validated on simultaneous recordings, then used outside the scanner for neurofeedback. A later fMRI session tests if people learned to regulate the region.
   In the abstracts, and in the full text of the striatum paper, no prediction from outside EEG is compared with an fMRI course or map.
6. Mehta et al. (arXiv 2504.10752). Linear models for single people, two days, both inside the scanner; weaker across days.
7. Deep models that name use outside the scanner as the goal (NeuroBOLT arXiv 2410.05341, E2fNet arXiv 2502.08025, NVCode arXiv 2611.31194, a subcortical model 10.1101/2024.11.20.624528, a striatum model 10.1162/IMAG.a.1160):
   tested only on EEG recorded during fMRI. NVCode uses NATVIEW, but only its simultaneous runs.

What is left for us, as far as this search goes: a model trained only on EEG recorded during fMRI, not changed, tested on outside EEG of new people against their real fMRI, next to scanner-off and inside EEG of the same person and day.

## Files
- Locked before the result: `PROTOCOL_outside.md`, `LOCK.txt`, `recs.py`, `out_eeg.py`, `eeg_check.py`, `out_feat.py`, `out_model.py`, `scoring.py`, `rule.py`, `null.py`, `out_score.py`, `fig.py`, `lock.py`, `lib/` (unchanged copies of the model and of the cleaning code).
  Also locked: `get.py`, `runs.csv` and `runs_used.json`. They are the files of `../twoday` (same checksums) and must lie beside these scripts to run them.
- `results/results.json`: every score, difference and control of the protocol. `results/people.csv`: person by person. `results/cycle.csv`, `results/map.csv`: courses and maps.
- `results/regions_*.json`, `results/after*.json`, `results/all_regions_*.csv`, `results/explore.json`, `results/slow.json`, `results/coupling.json`: addenda and search for reasons.
- `results/real_response.csv`: real response of all signals to the flicker, behind the choice of the four regions. `results/restcheck.json`, `results/restcheck_path.json`, `results/timezero.json`, `results/allpairs.json`: controls and comparisons added last.
- `results/predictions.npz`: predictions of all three arms for 64 regions and two global signals, the real fMRI they were scored on, stimulus courses (7.9 MB). Git ignores `*.npz` in this project, so this file is not in a commit unless it is added by hand.
- `figure_outside.png`: cuneus over the cycle, real and predicted from the three kinds of EEG, and the map. `figure_regions.png`: the four visual regions for the two trainings.
- On the machine nat only, gone when it ends (12/29, about 22:30 UTC): `/data/outside/raw` (28 GB), `/data/outside/eeg` (cleaned EEG, 1 GB), `/data/outside/cache3` and `cache3n` (features, 2.3 GB each), `/data/outside/run` (fits and nulls, 18 GB).
  All of it can be made again from the public bucket with these scripts and those of `../twoday`.
