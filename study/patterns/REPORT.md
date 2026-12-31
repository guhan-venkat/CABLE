# What CABLE reads from the EEG (12/29)

**Answer.** CABLE reads the EEG that really goes with the fMRI. Its maps and the measured ones agree at r = .96 to .98 in both data sets. What is left in the fMRI after the prediction is subtracted is a faint copy of the same map, a third of its size. The maps show known physiology: high alpha power goes with a low signal in visual cortex about 8 s later and with a high signal in the thalamus after 2 to 4 s; delta and theta go with a high global signal after 2 to 4 s, and in the measured data theta does so more in drowsy people. Three limits belong beside it. About half of the measured relation is shared with the heart. Much of the map is a rise and fall of all bands together. And beyond the global signal only the relations of visual cortex and the thalamus repeat in both sets. (Heschl's gyrus and the putamen also have some significant cells in both, but their maps are not shown to agree between the sets.)

This analysis is descriptive. Nothing was tuned, and no choice was made from it. PROTOCOL.md covers one of its relations: theta with the global signal in drowsier people is test A1, on the same ds003768 scans (see CHECK.md). No locked test covers the rest.

## What was done

For every test scan, the predicted signal (from the model that never saw the person) was correlated with the log power of 26 channels x 22 bands of 2 Hz (family cf2, plain) at 31 lags. The measured signal was treated the same way. Fisher z, mean over the scans of a person, then people as units: t tests, false discovery rate .05 over the 17,732 cells of a map. NeuroBOLT data: 22 people, 29 scans. ds003768 rest: 32 people, 57 scans.

*Delay.* All delays here run from the middle of the 2 s EEG window to the middle of the volume. A lag of x s in Methods is a delay of x + 1.65 s. Lags 0 to 24 s are delays 1.65 to 25.65 s. The model itself uses lags 0.8 to 24 s, so the first column of the maps (1.65 s) is outside the model.

*Bands.* The 2 Hz grid has its edges at odd numbers. Alpha is 9-13 Hz and theta 3-7 Hz, as in the alertness index; delta is 1-3 Hz. "Posterior" is the mean of P3 P4 O1 O2 P7 P8 Pz POz Oz.

## 1. Which bands, where and when

Mean over people (Fisher z, equal to r at this size) with 95% interval, and the number of people with the sign of the mean. The later window is the one the known facts name (5 to 8 s). The earlier one was set after a first look at the maps, so its numbers describe and do not test; it fits the delays that Feige (2005) and de Munck (2007) report for the thalamus.

| Relation (posterior channels) | Delay | NeuroBOLT, predicted | NeuroBOLT, measured | ds003768, predicted | ds003768, measured |
|---|---|---|---|---|---|
| alpha, visual cortex | 5.7 to 8.1 s | -.23 [-.28, -.19], 22/22 | -.14 [-.18, -.10], 22/22 | -.20 [-.23, -.17], 32/32 | -.11 [-.14, -.09], 32/32 |
| beta 17-23 Hz, visual cortex | 5.7 to 8.1 s | -.24 [-.28, -.20], 22/22 | -.14 [-.18, -.10], 22/22 | -.17 [-.19, -.14], 32/32 | -.10 [-.12, -.07], 31/32 |
| alpha, precuneus | 5.7 to 8.1 s | -.11 [-.15, -.06], 20/22 | -.06 [-.09, -.02], 17/22 | -.14 [-.16, -.11], 32/32 | -.06 [-.08, -.04], 30/32 |
| alpha, thalamus | 2.5 to 4.9 s | +.23 [.19, .27], 22/22 | +.12 [.07, .16], 20/22 | +.11 [.08, .15], 30/32 | +.05 [.03, .07], 26/32 |
| alpha, thalamus | 5.7 to 8.1 s | +.07 [.05, .10], 20/22 | +.04 [.01, .08], 15/22 | -.10 [-.13, -.08], 32/32 | -.04 [-.06, -.02], 28/32 |
| theta, global signal | 2.5 to 4.9 s | +.13 [.10, .16], 22/22 | +.08 [.05, .11], 19/22 | +.16 [.14, .19], 31/32 | +.08 [.06, .10], 29/32 |
| delta, global signal | 2.5 to 4.9 s | +.16 [.13, .20], 22/22 | +.10 [.07, .14], 19/22 | +.19 [.17, .22], 32/32 | +.10 [.08, .12], 31/32 |

Peak of the course over delay (95% interval from 2,000 draws of people):

| Alpha, posterior channels | NeuroBOLT, predicted | NeuroBOLT, measured | ds003768, predicted | ds003768, measured |
|---|---|---|---|---|
| thalamus highest at (s) | 3.8 [3.6, 3.9] | 3.6 [2.5, 4.0] | 3.2 [2.9, 3.4] | 2.1 [1.7, 2.6] |
| thalamus highest at (s), global signal removed | 4.2 [4.1, 4.5] | 4.5 [4.0, 4.9] | 3.8 [3.5, 3.9] | 3.9 [2.3, 4.0] |
| visual cortex lowest at (s) | 8.4 [8.2, 9.8] | 8.5 [8.1, 10.3] | 8.1 [7.6, 8.5] | 8.0 [6.8, 8.7] |
| visual cortex lowest at (s), global signal removed | 5.4 [4.2, 5.6] | 5.8 [5.0, 7.8] | 5.4 [4.2, 5.6] | 5.5 [4.0, 6.5] |
| thalamus ahead by (s) | 4.6 [4.4, 6.0] | 4.9 [4.4, 7.0] | 4.9 [4.5, 5.4] | 5.9 [4.8, 6.8] |
| thalamus ahead by (s), global signal removed | 1.2 [.1, 1.5] | 1.4 [.2, 3.1] | 1.6 [.4, 1.8] | 1.6 [.2, 3.6] |

| Known fact | Our maps |
|---|---|
| Alpha goes with a lower signal in occipital and parietal cortex at 5 to 8 s | **Agrees**, both sets, predicted and measured. Beta at 17-23 Hz does the same and is as strong. |
| Alpha goes with a higher signal in the thalamus at 5 to 8 s | **Agrees in sign, not in time.** The thalamus is high at 2 to 4 s. At 5.7 to 8.1 s it is still a little high in NeuroBOLT and already low in ds003768. The literature says the same: positive at a mean delay of about 2.5 s and not found with a standard 6 s response (Feige 2005), and earlier than occipital cortex by some seconds (de Munck 2007). |
| Delta and theta go with the global signal in drowsiness | **Agrees.** High at 2 to 4 s, low from about 10 s on. In the measured data the early theta relation is larger in drowsier people: rank correlation with the alertness index -.66 (p = .0008) in NeuroBOLT and -.41 (p = .02) in ds003768 (theta averaged over all 26 channels, as in test A1; over the posterior channels -.75 and -.44). The model shows this difference in NeuroBOLT (-.51, p = .015) but not in ds003768 (-.11, p = .54). |

*Where.* The relations cover the whole scalp. In NeuroBOLT alpha with visual cortex is strongest at Pz (-.30 in the prediction, -.18 measured) and weakest at the front (-.20, -.13). In ds003768 it is strongest at P3, P4 and Pz (-.23 in the prediction, -.12 to -.14 measured) and weakest at the front (-.17, -.09). Alpha with the thalamus has no posterior focus: it is nearly even over the head in NeuroBOLT (.23 to .29 in the prediction) and strongest at F7, F8 and Fp1 in ds003768 (.18, against .12 over the occipital channels). All 26 channels are significant in all twelve scalp maps. This is not the reference at FCz: with an average reference the maps are as flat (see Checks).

*The global signal shifts the delays.* It rises early and falls late. This pulls the thalamus peak forward and pushes the trough of visual cortex back. With the global signal regressed out, visual cortex is lowest at 5.4 to 5.8 s and the thalamus highest at 3.8 to 4.5 s. The order stays, the distance shrinks from 5 s to 1 to 2 s. **The paper should not present 5 s as a delay between the two regions without this sentence.**

## 2. Model map against real map

r over all channel x band x delay cells, 95% interval by leaving out one person at a time. "Scalp pattern only": the mean over channels is taken out of every band x delay cell first. "One person": the person's own two maps, mean over people.

| Signal | NeuroBOLT, all cells | scalp pattern only | one person | ds003768, all cells | scalp pattern only | one person |
|---|---|---|---|---|---|---|
| visual cortex (cuneus) | .98 [.95, .99] | .82 [.70, .89] | .74 | .97 [.96, .99] | .80 [.73, .85] | .67 |
| Heschl's gyrus | .98 [.96, .99] | .84 [.73, .91] | .79 | .98 [.97, .99] | .82 [.75, .87] | .72 |
| middle frontal gyrus | .97 [.93, .99] | .71 [.57, .81] | .66 | .97 [.95, .98] | .67 [.59, .74] | .60 |
| precuneus | .98 [.95, .99] | .78 [.61, .87] | .72 | .96 [.94, .98] | .73 [.63, .81] | .64 |
| putamen | .96 [.90, .99] | .66 [.52, .77] | .61 | .96 [.93, .98] | .66 [.54, .76] | .57 |
| thalamus | .98 [.96, .99] | .60 [.46, .71] | .70 | .97 [.95, .98] | .65 [.56, .72] | .63 |
| global signal | .98 [.96, .99] | .83 [.70, .90] | .78 | .98 [.96, .99] | .83 [.77, .88] | .75 |

- The agreement is not only that both maps use the same EEG. The model map of one half of the people fits the measured map of the *other* half at .88 to .94. The measured maps of the two halves fit each other less well, at .80 to .91, because they carry fMRI noise (500 random halves).
- Of the cells that are significant in the measured map, 99.9 to 100% have the same sign in the model map.
- **What the model leaves over.** On average over people, measured minus predicted has no significant cell in NeuroBOLT and 0 to 3% in ds003768. The mean size of r falls from .034-.055 to .011-.017 (NeuroBOLT) and from .030-.048 to .008-.014 (ds003768); chance gives .008. What is left has the shape of the measured map (r = .74 to .86). So the model reads the right EEG and undershoots a little. What it misses is almost only the newest EEG (1.65 s, lag 0), which it does not get: in ds003768 782 of the 1,060 significant leftover cells lie there, and without that column 2 of 120,120 cells pass.
- The high numbers rest mostly on the course over bands and delays, which all channels share. The scalp pattern alone agrees at .60 to .84.
- The maps of the seven signals look alike, because the global signal is in all of them. The model map fits its own measured map best in 6 of 7 signals (NeuroBOLT) and 5 of 7 (ds003768). With the global signal regressed out: 5 of 6 and 6 of 6.

## 3. The two data sets

| Signal | model, model | measured, measured | model NeuroBOLT, measured ds003768 | scalp pattern only: model | measured | global signal removed: model | measured |
|---|---|---|---|---|---|---|---|
| visual cortex (cuneus) | .95 [.92, .97] | .92 [.88, .94] | .93 [.89, .96] | .58 [.47, .66] | .39 [.25, .51] | .91 [.85, .95] | .80 [.60, .90] |
| Heschl's gyrus | .90 [.86, .93] | .89 [.74, .95] | .90 [.83, .94] | .53 [.42, .63] | .41 [.27, .54] | .10 [-.28, .45] | .34 [-.33, .78] |
| middle frontal gyrus | .93 [.89, .95] | .90 [.84, .94] | .91 [.86, .95] | .45 [.30, .57] | .30 [.21, .39] | .58 [.35, .74] | .32 [-.09, .64] |
| precuneus | .90 [.84, .93] | .91 [.83, .95] | .92 [.85, .96] | .52 [.41, .62] | .38 [.24, .50] | -.14 [-.46, .23] | .20 [-.23, .57] |
| putamen | .82 [.74, .88] | .79 [.53, .92] | .84 [.70, .92] | .47 [.35, .59] | .28 [.17, .39] | .46 [.19, .66] | .44 [-.08, .77] |
| thalamus | .78 [.71, .83] | .78 [.63, .87] | .81 [.70, .88] | .20 [.05, .34] | .12 [.02, .22] | .40 [.20, .57] | .51 [.12, .77] |
| global signal | .96 [.93, .97] | .94 [.90, .96] | .95 [.93, .97] | .59 [.47, .69] | .46 [.33, .58] | - | - |

The sets differ in site, cap and instructions (eyes closed in NeuroBOLT, open or closed at will in ds003768). The other direction, model of ds003768 against measured NeuroBOLT, gives .73 to .93. Fpz, POz, FT9 and FT10 are interpolated in ds003768; without them the numbers are the same (.78 to .96). The thalamus agrees least: in ds003768 its map is close to that of the cortex (.87 to .95), in NeuroBOLT it is not (.47 to .83). Beyond the global signal, visual cortex repeats clearly and the thalamus partly. Heschl's gyrus and the precuneus do not.

## 4. Thalamus against cortex

Thalamus minus the mean of cuneus, Heschl's gyrus, middle frontal gyrus and precuneus, person by person:

| Thalamus minus the mean of four cortical signals | Delay | NeuroBOLT, predicted | NeuroBOLT, measured | ds003768, predicted | ds003768, measured |
|---|---|---|---|---|---|
| alpha | 2.5 to 4.9 s | +.20 [.15, .26], 22/22 | +.11 [.07, .15], 20/22 | +.10 [.08, .12], 30/32 | +.05 [.03, .08], 28/32 |
| alpha | 5.7 to 8.1 s | +.21 [.16, .27], 22/22 | +.13 [.08, .17], 20/22 | +.05 [.02, .07], 25/32 | +.04 [.02, .06], 25/32 |
| beta | 2.5 to 4.9 s | +.20 [.15, .25], 22/22 | +.11 [.06, .15], 20/22 | +.10 [.08, .11], 31/32 | +.06 [.04, .08], 27/32 |
| beta | 5.7 to 8.1 s | +.20 [.16, .25], 22/22 | +.12 [.07, .16], 20/22 | +.05 [.03, .06], 26/32 | +.04 [.02, .05], 25/32 |
| theta | 2.5 to 4.9 s | .00 [-.04, .03], 12/22 | -.02 [-.04, .01], 10/22 | -.03 [-.06, -.01], 6/32 | -.01 [-.03, .00], 11/32 |
| theta | 5.7 to 8.1 s | +.04 [.02, .07], 18/22 | +.02 [.00, .03], 16/22 | -.02 [-.04, .01], 14/32 | .00 [-.01, .02], 17/32 |
| delta | 2.5 to 4.9 s | +.01 [-.02, .04], 10/22 | .00 [-.03, .04], 9/22 | -.01 [-.03, .02], 18/32 | -.01 [-.02, .01], 13/32 |
| delta | 5.7 to 8.1 s | +.09 [.05, .12], 20/22 | +.05 [.02, .07], 17/22 | +.02 [.00, .03], 22/32 | +.02 [.00, .03], 19/32 |

The model reads posterior alpha and beta power upwards for the thalamus compared with the cortex, in every person of NeuroBOLT and in 30 (alpha) and 31 (beta) of 32 people of ds003768. The difference is largest at Pz and P4, 17-21 Hz, 4 to 6 s. Theta hardly differs between the two. Delta differs clearly only in NeuroBOLT, and only later: at 5.7 to 8.1 s the thalamus is still high when delta is high (+.09 against cortex, 20 of 22 people). The difference map of the model fits the measured one at .96 [.89, .99] and .83 [.71, .90], and the measured difference maps of the two sets fit each other at .71 [.43, .87].

## 5. Control: the signals of other people

Ten other people for every person, 7 signals, predicted and measured, both sets: 280 maps. 15 of them had any significant cell (5%, as expected by chance), at most 6 of 17,732 cells. The mean size of r is .008, against .079 to .081 (prediction) and .037 to .045 (measured) with the right scan.

## Checks

- **The predictions are the scored ones.** Mean r recomputed from the files: .4445 and .3968; the log has .445 and .397.
- **Everything once more from the raw files** (reference.py: windows cut at the triggers, channels by name, no feature cache, no row rule): r = .992 to .998 with maps.py for every one of the 28 maps, largest gap .043 in one cell. EEG recorded about 10 s *after* the volume gives about 0 (-.01 to +.05; check.py).
- **Reference.** Average of the 26 channels in place of FCz: maps agree at .96 to .99, the scalp maps stay flat.
- **Slow drift** (polynomials up to order 4 taken out of the EEG power) and **no alertness term**: maps agree at .997 or better.
- **Relative power** (each band against the mean of all bands; fig_patterns_relative): the relative maps are not the plain maps over again (r = .36 to .62 between them for the prediction, .42 to .68 measured), because much of the plain map is all bands moving together. Alpha with visual cortex (-.14 and -.15 predicted, -.09 in both sets measured) and theta with the global signal (+.08 and +.10, +.05 in both) hold in both sets. Alpha with the thalamus holds in NeuroBOLT (+.09 predicted, +.05 measured) but is hardly there in ds003768 (+.03, +.01 [-.01, .03]).
- **Heart and movement.** Heart rate and the spread of the beat intervals (lags from 4 s after to 24 s before the volume) taken out of both sides:

| Removed from EEG and fMRI | mean size of r, measured | alpha, visual cortex | alpha, thalamus | theta, global | delta, global |
|---|---|---|---|---|---|
| NeuroBOLT: nothing | .045 | -.14 [-.18, -.10] | .12 [.07, .16] | .08 [.05, .11] | .10 [.07, .14] |
| NeuroBOLT: heart of another person | .045 | -.14 [-.18, -.10] | .12 [.07, .16] | .08 [.04, .11] | .10 [.06, .14] |
| NeuroBOLT: own heart | .023 | -.10 [-.14, -.06] | .07 [.03, .11] | .04 [.00, .07] | .06 [.02, .10] |
| ds003768: nothing | .037 | -.11 [-.14, -.09] | .05 [.03, .07] | .08 [.06, .10] | .10 [.08, .12] |
| ds003768: heart and movement of another person | .037 | -.11 [-.13, -.08] | .05 [.03, .07] | .08 [.06, .11] | .11 [.09, .13] |
| ds003768: own heart | .019 | -.09 [-.11, -.07] | .01 [-.01, .03] | .04 [.02, .06] | .05 [.03, .07] |
| ds003768: own heart and movement | .016 | -.09 [-.11, -.06] | .02 [.00, .03] | .03 [.01, .04] | .04 [.02, .06] |

  The person's own heart takes away half of the measured relation, the heart of another person nothing. Alpha with visual cortex keeps .7 to .8 of its size. The early rise of delta and theta with the global signal keeps about half. Alpha with the thalamus is not shown any more in ds003768.

## What not to claim

- Not "the thalamus is high 5 to 8 s after alpha". It is 2 to 4 s.
- The relation between alpha and the thalamus is solid in NeuroBOLT only. In ds003768 the early rise spans all bands, is strongest at the front, is hardly there in relative power (+.01 measured) and is no longer shown once the heart is taken out (.01 [-.01, .03]). In NeuroBOLT it holds in relative power (+.05) and without the heart (.07 [.03, .11]).
- Not "alpha only" from the plain maps. For a statement about one band, cite the relative ones.
- Not "a blood response to delta and theta" for the early rise. It begins before the EEG. With the EEG 0.8 s *after* the volume, delta and theta already go with the global signal at .07 to .10, and alpha with the thalamus at .04 to .06; at 3.2 s after, .05 to .06 and .02 to .03 (check.py, single channels). Part of that is smear, part may be an arousal that starts earlier than the change in EEG power.
- Not "region-specific" for the middle frontal gyrus and the precuneus. With the global signal regressed out their measured maps have at most 2 significant cells of 17,732 in either set (middle frontal gyrus, ds003768), so there is almost nothing to check the model against. For comparison (share of significant cells, NeuroBOLT and ds003768): thalamus 43 and 10%, visual cortex 12 and 14%, Heschl's gyrus 3 and 16%, putamen 9 and 2%.
- Not "the model knows who is drowsy" for ds003768.
- The early rise of all bands at 2 to 6 s may contain movement, eye or muscle activity. Eye and muscle channels exist in NeuroBOLT and were not tested here.
- Delays are smeared, because EEG power and fMRI are both slow. The slice reference of the released NeuroBOLT fMRI is not stated, which leaves up to 1 s of doubt there.
- r is higher for the prediction than for the measured signal by construction, because the prediction contains no fMRI noise.

## A lead, not tested

In all seven signals of both sets the largest positive leftover sits at 1.65 s (r up to .083, t 3.8 to 7.7). That is lag 0, which CABLE does not get, and the relation goes on for EEG recorded just after the volume. Adding lag 0, and for offline use a few lags after the volume, may give a little. It would need its own locked test.

## Text for the paper

**Results.** The weights of a linear model do not tell which EEG goes with its output, because its inputs are correlated \citep{haufe2014interpretation}. We therefore correlated each predicted signal with the log power of every channel and 2~Hz band at delays of 2 to 26~s, and did the same with the measured signal (figure~\ref{fig:patterns}). The two kinds of map agreed at $r=.96$ to .98 in both data sets. After the prediction was subtracted from the measured signal, a faint copy of the map was left, a third of its size, with no significant cell in the NeuroBOLT set and at most 3\% in ds003768. The maps follow known physiology. When posterior alpha power (9--13~Hz) was high, the signal in visual cortex was low about 8~s later \citep{goldman2002simultaneous,moosmann2003correlates} and that in the thalamus high after 2 to 4~s \citep{feige2005cortical,demunck2007hemodynamic}; with the global signal regressed out the two delays moved together, to about 5.5 and 4~s. High delta and theta power went with a high global signal after 2 to 4~s and a low one after 10~s and more. In the measured data the early rise with theta was larger in drowsier people of both sets ($\rho=-.66$ and $-.41$ with the alertness index); the predictions showed this in the NeuroBOLT set only. Much of the map is a change of all bands together. Measured against the mean of all bands, high alpha power still went with a low signal in visual cortex, and high theta power with a high global signal, in both sets. The maps of the two sets resembled each other ($r=.78$ to .96), although site, cap and instructions differed. About half of the relation is shared with the body: with the person's own heart rate and beat intervals regressed out, the measured correlations fell to half of their size, while another person's heart left them unchanged. The relation between alpha power and visual cortex held best (.7 to .8 of its size); that with the thalamus was no longer shown in ds003768.

**Caption.** The EEG that goes with the predicted and with the measured fMRI. NeuroBOLT data, 22 people. (a)--(c) Correlation of the signals that CABLE predicts for people it never saw with log EEG power, by frequency and delay, averaged over nine posterior channels (large dots in (d)). Visual cortex is the cuneus signal. (e)--(g) The same for the measured signals. Blue: the fMRI signal is low when power is high. Orange: it is high. Cells that do not pass a false discovery rate of .05 are faded ($t$ tests over people). The delay runs from the middle of the 2~s EEG window to the middle of the volume. (d), (h) The correlation at each channel at the centre of the dashed boxes. The $r$ in (e)--(g) compares the two maps over all channels, bands and delays. The measured maps are paler because noise in the fMRI lowers every correlation.

**Methods, if wanted.** To see which EEG goes with a signal, we correlated it, scan by scan, with the log power of each channel in 22 bands of 2~Hz (the unaligned features) for 31 delays in steps of 0.8~s. Delays run from the middle of the EEG window to the middle of the volume; a lag of $x$~s in the model is a delay of $x+1.65$~s, so the model uses the delays from 2.45~s on. The correlations were Fisher-transformed and averaged over the scans of a person. In a second version, the mean of a channel over all 22 bands was subtracted from each band. People were the units of a $t$ test in each of the 17,732 cells, with the false discovery rate held at .05 per map. Intervals for the agreement of two maps come from leaving out one person at a time, those for the delay of a peak from 2,000 bootstrap samples of people. To take out the body, heart rate and the spread of the beat intervals, with smooth lags from 4~s after to 24~s before the volume, were regressed out of the EEG power and of the fMRI signal. The fMRI of ten other people and the heart of another person served as controls.

**Two references are missing in refs.bib** (checked at Crossref):

```
@article{haufe2014interpretation,
  author  = {Haufe, Stefan and Meinecke, Frank and G{\"o}rgen, Kai and D{\"a}hne, Sven and Haynes, John-Dylan and Blankertz, Benjamin and Bie{\ss}mann, Felix},
  title   = {On the interpretation of weight vectors of linear models in multivariate neuroimaging},
  journal = {NeuroImage}, volume = {87}, pages = {96--110}, year = {2014}, doi = {10.1016/j.neuroimage.2013.10.067}
}
@article{feige2005cortical,
  author  = {Feige, Bernd and Scheffler, Klaus and Esposito, Fabrizio and Di Salle, Francesco and Hennig, J{\"u}rgen and Seifritz, Erich},
  title   = {Cortical and subcortical correlates of electroencephalographic alpha rhythm modulation},
  journal = {Journal of Neurophysiology}, volume = {93}, number = {5}, pages = {2864--2872}, year = {2005}, doi = {10.1152/jn.00721.2004}
}
```

The earlier studies were read as abstracts, not in full.

## Files and commands

| File | What |
|---|---|
| fig_patterns.pdf, .png | the figure for the paper (NeuroBOLT data), 7 inches wide |
| fig_patterns_ds003768, fig_patterns_relative | the same for ds003768, and with relative power; for the supplement |
| ../results/patterns.json | averaged maps (r x 1000: signal x channel x band x delay), posterior maps with t and threshold, all numbers above |
| maps.py | person maps and control maps |
| stats.py | group maps, tests, comparisons |
| check.py, reference.py | the recomputation from the raw files, and the average reference |
| fig.py | the figures; uses paper/figures/make.py |
| tables.py | prints the tables of this report from patterns.json |

Hub: `EVIDENCE=/data/evidence`, set C1a, predictions `/data/out/c/C1a_to`. cpu2: `EVIDENCE=/data/evidence4 FOLDS=/data/folds2`, set C3, predictions `/data/out/c/C3_to`. cablea.py and heart.py have to lie beside the scripts (used: cablea.py sha1 8acbf42c, heart.py from jne/model, sha1 2a16aa96). The one later change to cablea.py, in commit 2c50bc8, concerns the unfiltered fMRI (Yraw), which these scripts do not read.

```
python maps.py SET PRED_DIR OUT; python stats.py control SET OUT; python stats.py set SET OUT      # on each machine, about 2 min, 2 GB
python reference.py SET OUT PRED_DIR 3                                                             # about 3 min
python stats.py both OUT OUT/patterns.json; python fig.py OUT OUT/fig                              # hub, after copying two_C3.npz, set_C3.json, control_C3.json and ref_C3.json there
```

The person maps (maps_*.npz, 330 to 570 MB) stay on the machines in /data/out/patterns and go when the machines go. They can be made again with the commands above.
