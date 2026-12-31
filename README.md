# CABLE: predicting fMRI from EEG and heart rate in new people

CABLE (causal alignment of band-limited EEG) predicts fMRI signals of a person from the EEG recorded at the same time. It learns from other people and needs no fMRI, no label and no calibration recording of the new person. It is a linear model on EEG spectra and channel covariances, each aligned to the recording's own past.

Heart rate can be added as a second input and makes the predictions more accurate. Together with the fMRI around a gap, the same model estimates volumes that are missing from a scan.

This repository holds the model with trained weights, and the code and the per-person results of the study that compares it with five neural networks trained on the same people.

## Results

Pearson's r between predicted and measured fMRI in people that no model had seen, averaged over seven signals (cuneus, Heschl's gyrus, middle frontal gyrus, precuneus, putamen, thalamus, global signal). All models in a row were trained on the same people.

| Data | People | CABLE, EEG alone | Best neural network | Heart rate alone, published curve |
|---|---:|---:|---:|---:|
| Penn State data (ds003768, rest) | 32 | **0.40** | 0.36 | 0.31 |
| NATVIEW (films, rest, checkerboard) | 22 | **0.34** | 0.31 | 0.31 |
| Oddball data (ds000116) | 17 | **0.21** | 0.17 | 0.24 |
| NeuroBOLT data (17 of these people were used to design CABLE) | 22 | **0.44** | 0.39 | 0.31 |
| UCL data, trained on the NeuroBOLT data | 16 | **0.21** | 0.17 | 0.26 |
| Oddball data, trained on the NeuroBOLT data | 17 | **0.19** | 0.15 | 0.24 |

- Averaged over the 93 people of the first four rows, CABLE reaches 0.36, one of its twelve linear models alone 0.35, the best network of each data set 0.32 and heart rate alone 0.30. Over the two new sites CABLE reaches 0.20 and the best network 0.16.
- CABLE is more accurate than every published network that we trained, in every row. In NATVIEW the difference from the best one, SIREN, is not significant (0.020, 95% interval -0.004 to 0.045).
- On the five published folds of BOLDFlow, a network with 96 million weights, CABLE reaches 0.45 over 64 regions. The published values are 0.33 and, for the mean of 200 draws from that network, 0.34. (17 of these 22 people were used to design CABLE.)
- Two preprints report higher values than ours: NVCode 0.51 in the NeuroBOLT data and 0.46 in the Penn State data, without naming the test people, and the first version of MEL 0.49 in the NeuroBOLT data. The MEL network reached 0.39 when we trained it.
- The features matter more than the type of model. Networks that receive CABLE's features gain 0.028 on average, and the average of three such networks comes within 0.008 of CABLE (54 people). On these features the size of a network changes almost nothing. SIREN, which starts from the voltage, gains from more weights but stays behind CABLE at every width that we tried.
- Regressing out heart rate and the other recorded body signals lowers the correlation by a third to two thirds, depending on the data set. CABLE stays ahead of the networks when these signals are regressed out, and it adds to a model of all of them. When the models are trained on fMRI without these signals, one of CABLE's linear models stays ahead of the networks that were trained again (the MEL network in three data sets, SIREN in two), and so does CABLE itself in the two data sets where it was trained again. NATVIEW was not part of this test.
- Heart rate alone, passed through a published response curve, does not differ significantly from the mean accuracy of the networks in two data sets, is behind it in one and ahead of it in one; over the 93 people no single network is significantly more accurate than it. At the two new sites it is more accurate than every EEG model trained on one data set. We recommend it as a baseline for every model of this kind, on fMRI that has been cleaned in the same way: stricter cleaning lowers it from 0.31 to 0.15 in the Penn State data, and CABLE from 0.40 to 0.25.
- EEG and heart rate together reach 0.29 to 0.49. Gaps of 42 s in a scan are estimated at r = 0.42 to 0.63, against 0.26 to 0.34 from the surrounding fMRI alone. If the EEG is unusable at the same moments, only heart rate helps.

The results for every person are in [`study/results/`](study/results/). [`study/PROTOCOL.md`](study/PROTOCOL.md) is the log of the tests, and [`study/results/expectations.tsv`](study/results/expectations.tsv) lists what we expected before each score and what was found. In the released log, file paths and notes on how the work was organized are reworded; dates, expectations and results are as written.

What this copy can and cannot show: the commits that the log names belong to our working repository, which is not public, so the order of locks and scores cannot be checked here. The checksums in `study/outside/` and `study/twoday/` can (`tests/test_locks.py`). The reviews, rebuilds and critical readings named in the log and the reports were done within the project, not by outside reviewers. The working notes they point to (`REVIEW.md`, `REFUTE.md`, `CHECK.md`, `BEFORE.txt`, `notes/`, `audit/`) are not part of this copy; the log and the reports summarize what they found. Neither are three records of earlier versions that the log cites (`BRIDGE_008_RESULTS.md`, `BRIDGE_012_RESULTS.md`, `experiments/bridge009/results/rev2/`). `jne/` in some programs, reports and result files is the folder `study/`.

## Use

`cable.py` and `gaps.py` need numpy and scipy, nothing else. The weights are in [`weights/`](weights/).

```python
import cable
model = cable.load("weights/cable_eeg.npz")                  # or cable_eeg_heart.npz, with heartbeats as a second input

# a finished recording: 26 channels x samples in microvolts, first sample = trigger of the first volume
y = cable.predict(model, eeg, fs, tr, n_volumes)             # volumes x signals; names in model["signals"]
y = cable.predict(model, eeg, fs, tr, n_volumes, beats)      # with cable_eeg_heart.npz; beats: R peaks in seconds after the first sample

# while a recording is running
live = cable.Live(model, fs)
live.push(new_samples)                                       # 26 x any number of samples
live.beat(t)                                                 # an R peak at time t in seconds, only for the weights with heartbeats
y = live.volume(t)                                           # the volume whose trigger comes at time t

# volumes that are missing from a finished scan, repetition time near 2.1 s
# fmri: volumes x 7 signals in the order of model["signals"], before any temporal filter, NaN where a volume is missing
import gaps
filled, sd = gaps.fill(cable.load("weights/cable_gaps.npz"), eeg, fs, tr, fmri, beats)
```

- Channels: `cable.CHANNELS`, in that order, against FCz or a reference close to it. Remove the artifacts of the scanner and of the heartbeat first.
- Predictions are in standard deviations of each signal. Ignore the first 24 s. CABLE is less accurate in the first minutes of a recording than later, because its running averages have little to go on; in the first 1.5 minutes of the Penn State scans one network (SIREN) was more accurate.
- Estimated volumes are not measurements. Mark them, and leave them out when you compute correlations between regions.
- The models were tested on EEG recorded inside the scanner. We could not show that they work outside it.

| Weights | Trained on | Input |
|---|---|---|
| `cable_eeg.npz` | 136 people, six data sets | EEG |
| `cable_eeg_heart.npz` | 109 people, five data sets | EEG and heartbeats |
| `cable_gaps.npz` | 54 people, NeuroBOLT and Penn State data | EEG, heartbeats and the measured volumes of the scan |

These weights were fitted on all the people listed and have no alertness term. The first two files average twelve linear models, `cable_gaps.npz` holds one. The results above come from other fits, which left the test people out: a score of these weights on one of their own data sets is not a test.

## The study

| Folder in [`study/`](study/) | Content |
|---|---|
| `model/` | the model ([`SPEC.md`](study/model/SPEC.md) describes it so that it can be rebuilt without the code), heart rate, missing volumes, scorers |
| `eeg/`, `fmri/`, `natview/`, `ucl/`, `scale/`, `build/` | from the raw files of the data sets to clean EEG, regional fMRI signals and features |
| `fair/`, `swap/`, `lodo/` | the neural networks, the exchange of inputs and models, data sets left out |
| `controls/`, `questions/`, `alert/` | alignment, body signals, delays, muscle and eye channels, alertness and other controls |
| `newsites/`, `patterns/`, `twoday/`, `outside/`, `heartcheck/` | further tests |
| `release/` | how the weights were made and how `cable.py` and `gaps.py` were checked against the training code |
| `chains/` | the command lines of all runs |
| `results/`, `paper/` | results for every person; programs of the tables and figures |

The feature sets of the twelve linear models are listed in `study/outside/lib/b9rev2.py`, which `study/model/cablea.py` imports. The `pca_k` values in that list belong to the first version of CABLE; `cablea.py` uses 40 components for every model.

The programs are a record of what was run. Most of them expect the folders of our machines (`/data`, `/sleep`) and need changes to run elsewhere. The environments are in `study/ucl/setup.sh`, `study/fair/gpu/setup.sh` and `study/chains/fmri_machine/envs.sh`.

All recordings are public: NeuroBOLT data (Hugging Face `NeurdyLab/NeuroBOLT`), ds003768, ds000116 and ds006040 (OpenNeuro), UCL (osf.io/94c5t) and NATVIEW (fcon_1000.projects.nitrc.org). No recording is copied here.

## Check

```
pip install numpy scipy pytest
pytest tests
```

The tests run the model on made-up EEG and recompute every comparison between models in the paper from the files in `study/results/`. They check that a prediction does not change when later EEG changes, that a running recording gives the same values as a finished one, and that the checksums written down before two of the tests still fit the files.

## Earlier version

`experiments/` and `protocols/` hold the first version of CABLE. It is also an average of twelve ridge regressions, but its weights do not move with alertness, and it has no heart rate as an input. It is described in a [preprint](https://doi.org/10.64898/2026.12.21.775936). Its scores on the Penn State and oddball data were computed before we found errors in our preprocessing of these two data sets, and the results above replace them. Some programs in `study/` still use parts of this code. [`experiments/README.md`](experiments/README.md) explains how to run it. The files of the preprint itself, with its figures and follow-up analyses, are at https://github.com/UnnatPar/CABLE.

## License

The code, the trained weights and the results in this repository are free to use, change and share under the GNU General Public License, version 3 ([`LICENSE`](LICENSE)). They come without any warranty. If you distribute them, or something built on them, it has to stay under the same license, with its source.

No recording and no repository of others is copied here. [`THIRD_PARTY.md`](THIRD_PARTY.md) lists the published code that some programs follow or load; these parts, and the table of atlas regions in `experiments/bridge004/`, keep the MIT license of their authors.

## Authors and citation

Guhan Venkat, Tejas Bharadwaj, Unnat Parsana, Ashay Sarda, Vihaan Shringi, Raigne Yongbin Kim (Presonance)

Until the paper on this version is published, please cite the preprint: Venkat G, Bharadwaj T, Parsana U, Sarda A, Shringi V and Kim R Y 2026 CABLE: ridge regression on subject-aligned EEG outperforms two neural-network EEG-to-fMRI models in unseen subjects *bioRxiv* https://doi.org/10.64898/2026.12.21.775936
