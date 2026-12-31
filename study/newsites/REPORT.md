# Every rival network on data sets it has not been trained on (parts H1, H2 and H3 of PROTOCOL.md)

Work of 12/29. The tests were locked at 14:40 UTC, before any score here. H1 was read at 15:12 UTC without UnEBOLT and at 18:23 with it, H2 at 15:22, H3 at 16:00.

## Results in short
- **H1, primary test, passes.** New site (UCL, 16 people), every model trained on NeuroBOLT only: CABLE r .206, the better MEL network .155. Difference +.050 [.015, .086], p .0096, ahead in 12 of 16. Predicted: +.05 (0 to +.10).
- **H1, the other rivals:** all three pass after Holm. SIREN .165 (+.041 [.004, .077], Holm p .032, 11/16), SPaRCNet .141 (+.064 [.016, .113], Holm p .019, 14/16), UnEBOLT .149 (+.056 [.024, .088], Holm p .007, 13/16). Predicted: +.04, +.05, +.08.
- **H2, trained on NeuroBOLT and ds003768 rest:** CABLE .240. MEL network .190 (+.051 [.010, .091], p .019, 12/16), SIREN .166 (+.074 [.040, .109], p .0001, 15/16), SPaRCNet .167 (+.073 [.037, .109], p .0004, 15/16). Predicted: +.04 each (0 to +.08). All three are inside.
- **H3, whole sets left out, all models on CABLE's components (not in the same sizes, see `CHECK.md`), holds:** linear estimator .296, SIREN .269, SPaRCNet .266. Linear minus the mean of the two networks: +.029 [.024, .034], p .00001, ahead in 105 of 119 people, and above zero in each of the five sets. Predicted: +.03 (+.01 to +.05).
- **Read H3 together with part F.** On the same splits, inputs and people the small one-layer network of part F has .298 and ties the linear estimator (.296, difference -.002 [-.004, .001]). H3 is a lead over two larger published networks, not over networks as such.
- No rival is ahead of CABLE on UCL. The full order of the models is not the same as on the familiar sets, though: see "What the text can say".

## H1: UCL, trained on NeuroBOLT alone
18 people (24 scans) train, sub03, 09, 15 and 21 (5 scans) stop the networks, 16 UCL people test.

| Model | mean r [95%] | CABLE minus it [95%] | p | Holm | ahead | cuneus | heschl | mfg | precuneus | putamen | thalamus | global |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **CABLE** (g = 0) | **.206** [.131, .281] | | | | 16/16 above 0 | .208 | .211 | .189 | .240 | .156 | .117 | .318 |
| MEL network, running scaling (the better one), **primary** | .155 [.086, .225] | +.050 [.015, .086] | .0096 | alone | 12/16 | .190 | .174 | .129 | .165 | .108 | .096 | .226 |
| SIREN | .165 [.091, .239] | +.041 [.004, .077] | .0316 | .032 | 11/16 | .202 | .183 | .139 | .173 | .089 | .116 | .254 |
| SPaRCNet | .141 [.070, .212] | +.064 [.016, .113] | .0097 | .019 | 14/16 | .163 | .164 | .111 | .136 | .081 | .116 | .217 |
| UnEBOLT | .149 [.076, .223] | +.056 [.024, .088] | .0025 | .007 | 13/16 | .215 | .164 | .117 | .154 | .085 | .100 | .210 |
| *shown beside* MEL network, scaled by training people | .154 [.080, .228] | +.052 [.019, .084] | .0037 |  | 13/16 | .200 | .169 | .133 | .158 | .107 | .090 | .220 |
| MEL ridge, scaled by training people | .161 [.086, .235] | +.045 [.013, .077] | .0075 |  | 12/16 | .204 | .166 | .149 | .160 | .115 | .106 | .224 |
| MEL ridge, running scaling | .156 [.082, .230] | +.049 [.016, .083] | .0059 |  | 13/16 | .184 | .168 | .146 | .162 | .121 | .101 | .212 |
| CABLE with alertness | .206 [.130, .282] | -.000 [-.013, .012] | .94 |  | 9/16 | .218 | .217 | .197 | .233 | .150 | .109 | .319 |

## H2: UCL, trained on NeuroBOLT and ds003768 rest
45 people (73 scans) train; the same four and rest sub03, 10, 16, 22, 28 (13 scans) stop the networks.

| Model | mean r [95%] | CABLE minus it [95%] | p | Holm* | ahead | cuneus | heschl | mfg | precuneus | putamen | thalamus | global |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **CABLE** (g = 0) | **.240** [.164, .317] | | | | 16/16 above 0 | .312 | .231 | .209 | .253 | .172 | .162 | .343 |
| MEL network, running scaling (the better one) | .190 [.122, .257] | +.051 [.010, .091] | .0193 | .0193 | 12/16 | .253 | .182 | .174 | .186 | .139 | .135 | .258 |
| SIREN | .166 [.086, .245] | +.074 [.040, .109] | .0001 | .0004 | 15/16 | .202 | .192 | .128 | .177 | .087 | .124 | .251 |
| SPaRCNet | .167 [.099, .236] | +.073 [.037, .109] | .0004 | .0008 | 15/16 | .205 | .201 | .124 | .162 | .095 | .132 | .250 |
| *shown beside* MEL network, scaled by training people | .177 [.101, .253] | +.063 [.024, .103] | .0038 | | 13/16 | .266 | .173 | .149 | .171 | .119 | .125 | .236 |
| MEL ridge, scaled by training people | .184 [.109, .258] | +.057 [.023, .091] | .0032 | | 13/16 | .275 | .172 | .154 | .177 | .126 | .134 | .246 |
| MEL ridge, running scaling | .178 [.104, .252] | +.062 [.024, .101] | .0031 | | 13/16 | .225 | .164 | .163 | .184 | .142 | .131 | .237 |
| CABLE with alertness | .237 [.159, .314] | +.004 [-.005, .012] | .38 | | 9/16 | .303 | .234 | .211 | .246 | .174 | .157 | .332 |

*Holm over the three rivals is an addition: the lock names none for H2.

## H3: whole sets left out, SIREN and SPaRCNet on CABLE's inputs
Five splits of `lodo.py`; people of all left-out sets are the units (22 + 32 + 27 + 16 + 22 = 119).

| | all | NeuroBOLT | ds003768 rest | ds006040 | UCL | NATVIEW | cuneus | heschl | mfg | precuneus | putamen | thalamus | global |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| people | 119 | 22 | 32 | 27 | 16 | 22 | | | | | | | |
| **linear estimator** | **.296** | .405 | .365 | .131 | .283 | .298 | .348 | .351 | .238 | .276 | .231 | .263 | .364 |
| SIREN | .269 | .361 | .332 | .113 | .238 | .298 | .301 | .321 | .224 | .252 | .204 | .237 | .341 |
| SPaRCNet | .266 | .374 | .342 | .105 | .240 | .262 | .308 | .316 | .224 | .261 | .185 | .218 | .348 |
| linear minus the mean of the two | **+.029** | +.037 | +.029 | +.021 | +.044 | +.018 | | | | | | | |
| 95% interval | .024, .034 | .022, .053 | .020, .037 | .014, .029 | .028, .060 | .008, .029 | | | | | | | |
| p | .00001 | .00001 | .00001 | .00002 | .0001 | .0023 | | | | | | | |
| ahead | 105/119 | 21/22 | 28/32 | 23/27 | 16/16 | 17/22 | | | | | | | |

Linear minus each network: SIREN +.027 [.021, .033], 98/119; SPaRCNet +.030 [.025, .035], 106/119. On NATVIEW SIREN alone ties the linear estimator (both .298).

**Is the lead larger on a new set than on a familiar one?** Not shown. Same people, same networks on the same inputs:

| | familiar sets (part D) | set left out (H3) | difference |
|---|---|---|---|
| NeuroBOLT, 22 | +.016 [.004, .028] | +.037 [.022, .053] | +.021 [.004, .039] |
| ds003768 rest, 32 | +.032 [.024, .040] | +.029 [.020, .037] | -.004 [-.014, .007] |
| both, 54 | +.026 [.019, .033] | +.032 [.024, .040] | +.007 [-.003, .016] |

**A weak point of H3, and what it costs the networks.** One epoch of H3 has 860 to 1,310 steps (mean 1,090), one epoch of part D about 190. The networks of part D were best after 800 to 1,300 steps, so in H3 the first chance to stop comes late, and 10 of the 30 networks were best at that first chance (2 of 198 in part D). This could have made the networks look worse than they are. So the same 30 trainings were repeated and their stopping people scored six times per epoch (`nets_fine.py`; planned after H3 had been read, so it is a check and not a test). Every sixth score equals the stored one in all 30 runs.

| r on the left-out people | as locked | stopping checked six times as often | change |
|---|---|---|---|
| SIREN | .269 | .268 | -.001 [-.003, .001] |
| SPaRCNet | .266 | .261 | -.005 [-.008, -.002] |
| linear minus the mean of the two | +.029 [.024, .034] | +.032 [.027, .037], 108/119 | |

Late stopping costs the networks nothing. The finer look helps them on the people they are stopped on (+.002) and not on the people of the new set. Written down before the result was the opposite, a gain of 0 to +.005 for the networks: that was wrong. The locked number is the one kinder to the networks.
What stays open: the settings of both networks were chosen on 17 development people, with much smaller training sets. Whether other settings would close the gap here was not tried.

## Beside the tests
- *More training people:* from H1 to H2 (UCL, same 16 people) CABLE gains +.035 [.019, .050], the MEL network +.034 [.022, .047], SPaRCNet +.026 [.009, .043], SIREN +.001 [-.023, .024].
- *Alertness term:* on UCL it changes CABLE by +.000 (H1) and -.004 (H2), neither shown.
- *Seeds:* single networks reach .151 to .167 (SIREN) and .134 to .144 (SPaRCNet) in H1, .156 to .169 and .158 to .178 in H2. The average of the three predictions is what is tested.

## What the text can say
- H1 and H2 hold for all rivals: on a site none of them has seen, CABLE predicts better than every one of them. Nobody has to be named ahead of it.
- "The order of the models is the same" is true for the first place, not for the places behind it. Familiar NeuroBOLT: MEL network .392, SIREN .388, SPaRCNet .377, MEL ridge .368, UnEBOLT .335 (MEL in its second version, as in H1 and H2, there scaled by the training people; corrected, .372 and .358 belong to its first version). UCL, H1: SIREN .165, MEL ridge .161, MEL network .155, UnEBOLT .149, SPaRCNet .141. UCL, H2: MEL network .190, MEL ridge .184, SPaRCNet .167, SIREN .166. Better wording: "CABLE stays first; the order behind it changes". The rivals were not tested against each other.
- The evidence for H1 and H2 is one new site with 16 people. The intervals of H1 reach down to +.004 (SIREN) and +.015 (MEL network).
- H3: on the same inputs a linear estimator predicts people of an unseen set better than SIREN and SPaRCNet, by .03, and as well as a small network (part F). [Check: the same components, but not in the same sizes. On the same numbers the lead is .014 to .020, and nothing is left of it on NATVIEW; `CHECK.md`, section 5.] Do not write that networks as such fall behind on new sets, nor that these two fall behind more there than on familiar ones: that growth is not shown.

## What was run, and how it follows the lock
| Part | Training people | Stopping people | Test | Models |
|---|---|---|---|---|
| H1 | 18 of NeuroBOLT (24 scans) | sub03, 09, 15, 21 (5 scans) | UCL, 16 people | CABLE, MEL network and ridge with both scalings, SIREN, SPaRCNet, UnEBOLT |
| H2 | 45: NeuroBOLT 18, ds003768 rest 27 (73 scans) | the same four and rest sub03, 10, 16, 22, 28 (13 scans) | UCL, 16 people | CABLE, MEL network and ridge with both scalings, SIREN, SPaRCNet |
| H3 | the other four sets without the stopping people | every sixth person of every training set | each of the five sets in turn, 119 people | linear estimator (the predictions of `lodo.py`, not run again), SIREN, SPaRCNet on the same component scores |

- *CABLE:* a copy of `model/cablea.py` with one line changed (`patch_model.py`), so that `ZS:a+b>c` knows `to`. Reported: the "nostate" prediction, g = 0, 12 members, penalty picked inside the training people (3000 in H1, 1000 in H2).
- *MEL:* `b9mel.mel_fit_predict` unchanged, 16 s Morlet energies through `corrected.energies`, both scalings. The one that is better on the UCL people counts. That is what the lock says, and it favours the rival. For H2 the lock names no scaling; the same rule was used.
- *SIREN, SPaRCNet on the EEG:* `fair/nets.py` unchanged (same md5 on the machine), its fixed settings, seeds 42, 2026, 114514, mean of the three predictions.
- *SIREN, SPaRCNet in H3:* the 40 component scores of every run before the running scaling, components of each split's training people as in `lodo.Inputs.design`; `nets.py --input m01`, the settings for maps of part D, the same three seeds. The components are the same for all models, the numbers are not: `nets.py` gives every component the same size and 30 plain lags, the linear estimator and the one-layer network of part F get them in CABLE's sizes, with an SD that starts from the training people, and with smooth lags. What this is worth: `CHECK.md`, section 5.
- *UnEBOLT:* authors' code through `fair/gpu/une_run.py`, unchanged, seed 12345, 20 epochs, 65 outputs, epoch with the lowest validation loss.
- *Scores* (`score.py`): r per scan and signal from volume 12 on against Ynb of the UCL cache (H3: the targets in the meta files of `lodo.py`), mean of the seven signals, scans averaged inside a person, people as units, 95% t intervals, two-sided sign flips with 100,000 draws. Holm over SIREN, SPaRCNet and UnEBOLT in H1.

## Checks
1. *Copy of the model code:* with `tv` it gives the stored run `ZS_ucl` back exactly (members 1, 5, 9, all 16 settings, largest difference 0). Not checked for all twelve members.
2. *People:* CABLE and the networks were fitted on the same 24 (H1) and 73 (H2) scans. No stopping scan and no UCL scan is in a fit. All 30 networks of H3 were trained and stopped on the scans of `lodo.splits`.
3. *Targets:* those inside the network arrays equal CABLE's in all 102 scans (difference 0). The trigger of volume 100 lies at 100 x TR within 5 ms, also for UCL (2.16 s).
4. *MEL path:* one fold of the main test (sub07) fitted again through this data path gives the stored predictions back (network 0, ridge 3e-8). One NeuroBOLT energy file computed again: difference 0. The ds003768 energies were taken as they are; their fingerprint is the one in PROTOCOL.md (897362ce83765e53, 57 files).
5. *Inputs of H3:* the exported scores, sent through CABLE's scaling and lags, give the design matrix of `lodo.py` (largest relative difference 1.4e-8, five splits). CABLE's linear estimator fitted on them for the split UCL gives the predictions of `lodo.py` (1.2e-7). The components `nets.py` finds in the files are the exported ones (r 1.000000, 40 scans of each split). The row of every volume is that of `lodo.py` in all 496 runs.
6. *Scrambled control:* every prediction against other people's scans. H1 and H2: all models between -.007 and +.001. H3: linear +.002, SIREN +.001, SPaRCNet .000. Every interval contains zero.
7. *Time:* moved by -4 to +4 volumes, every model has its largest r at 0, in all three tests.
8. *A second calculation* (`check_scores.py`: targets from other files, other code): all means agree within 1e-6. The linear scores of H3 equal `results/lodo_people.json` person by person (7e-6, rounding).
9. *p values:* all 65,536 sign patterns instead of draws change no p of H1 or H2 by more than .001.

## Commands
All folders are `/data/newsites` on the machine named; CABLE and MEL ran on the hub, the networks on gpu2.

    python splits.py                                   people of H1 to H3, from lodo.splits                       hub
    python patch_model.py; bash run_cable.sh 2 24      CABLE for H1 and H2                                        hub
    python morlet_ucl.py; python mel_new.py            energies of UCL; MEL network and ridge                     hub
    python h3_export.py; python h3_check_est.py        component scores and targets of H3; check 5                hub
    bash gpu_h1h2.sh; bash gpu_h3.sh                   SIREN and SPaRCNet: H1, H2; H3                             gpu2
    python h3_check_nets.py                            check 5 for nets.py                                        gpu2
    bash une_h1.sh wait                                UnEBOLT, H1                                                gpu2
    bash gpu_h3_fine.sh; python fine_check.py A B      H3 again with finer stopping, and that it is the same      gpu2
    python score.py h1|h2|h3 PRED OUT.json             tables and tests                                           hub
    python check_scores.py h1|h2|h3 PRED OUT.json      second calculation, time shifts                            hub
    python extras.py PRED DIR                          seeds, epochs, exact p, familiar against new               hub

Predictions: hub `/data/out/newsites` (PRED: cable_h1, cable_h2, mel, nets, nets_h3, une, fine). Results per person and signal: `../results/newsites_h1.json`, `newsites_h2.json`, `newsites_h3.json`, `newsites_h3_fine.json`.

## Deviations and problems
- *Not in the lock, added:* Holm in H2, MEL ridge, CABLE with alertness, everything under "Beside the tests", the comparison with familiar sets, and the finer stopping in H3 (planned after H3 was read).
- *CABLE's level on UCL was known before the lock.* Trained on all 54 people of both sets it had been read at 13:57 UTC (.250, log entry 17). By the log no network had been scored there, so no difference was known.
- *H1 was read before UnEBOLT was trained.* Its run was fixed before (code, seed, people, epochs), so nothing could be chosen.
- *119 people in H3, not 120.* The lock speaks of the sets of part F; in ds006040 the EEG of dg007 is invalid in all ten runs (share of valid rows 0), so `lodo.py` has 27 of its 28 people.
- *UnEBOLT, first try, 14:49 UTC:* out of GPU memory beside the two networks already on the card (a run peaks at 13.6 GB). The second try ran from 17:11 to 18:05 UTC, exit code 0, best epoch 12 of 20 (counted from 0), r .318 on its stopping people. It gets the EEG in microvolts divided by 100, as released; the EEG of UCL is smaller (median SD 11.8 against 18.6 microvolts), and nothing was done about that. It was no handicap: with the UCL EEG scaled up to the size of the training EEG the same weights reach .128, not .149 (`CHECK.md`).
- *Two of my jobs were stopped and started again* because memory ran low (CABLE on cpu2, then on the hub with fewer processes). Finished members were kept; they do not depend on the number of processes.
- *CABLE was fitted on the hub, not on cpu2*, with EVIDENCE=/data/lodo/ev and FOLDS=/data/lodo/folds.
- *`/data/out/c/ZS_ucl_g0` on cpu2 (NeuroBOLT and ds003768, all 54 people, to UCL):* its "ens" arrays are those of `ZS_ucl`, that is with alertness (g = .15, r .246), although the folder notes g = 0. Its "nostate" arrays are the g = 0 predictions (r .250, the number in the log) and equal those of `ZS_ucl`, which my copy of the code reproduces. So the quoted number is right; read "nostate" from that folder, never "ens".
