# How to run the first version of CABLE

This is the code of the preprint https://doi.org/10.64898/2026.12.21.775936. Its manuscript, figures and follow-up analyses are at https://github.com/UnnatPar/CABLE.
The present version of the model and its study are in [`../study/`](../study/), and [`../README.md`](../README.md) shows how to use it.

## What you need

- Python 3.10+ and a [Modal](https://modal.com) account. Every heavy step runs as a Modal app with its own pinned container image, so locally you only need:

  ```bash
  pip install -r experiments/requirements.txt
  modal setup                       # authenticate once
  modal volume create cable-data    # all intermediate data lives on this volume
  ```

- No data download by hand: the scripts fetch the public NeuroBOLT release (Hugging Face `NeurdyLab/NeuroBOLT`), OpenNeuro ds003768, the MNI template, NeuroBOLT's code and the LaBraM checkpoint inside their containers.
- Compute: the CABLE and MEL-ridge fits run on CPU. The NeuroBOLT re-runs (`b9nb*.py`), MEL-MLP (`b9mel.py`) and the LaBraM features (`b9fm.py`) use GPUs.

Run every command from the repository root.

## 1. NeuroBOLT dataset: download and features

```bash
modal run experiments/bridge009/b9nb.py::prepare        # NeuroBOLT EEG + DiFuMo-64 ROI series -> volume
modal run experiments/bridge005/b5feat.py::nb_only      # band power and regional targets on the 0.8 s grid
modal run experiments/bridge008/b8feat.py               # fine spectra (2 Hz bins, 1-45 Hz)
modal run experiments/bridge008/b8cov.py                # band-limited spatial covariances (4 bands)
modal run experiments/bridge008/b8cov7.py               # band-limited spatial covariances (7 bands)
modal run experiments/bridge009/b9cache.py              # aligned per-scan feature cache + targets
modal run experiments/bridge009/b9feat2.py              # strictly causal feature families used by CABLE
modal run experiments/bridge009/b9melfeat.py            # NeuroBOLT-exact TR targets and MEL tokens
```

## 2. Splits

The evaluation splits are committed (`experiments/bridge009/results/confirm_splits.json`, `c3_folds.json`).
`python experiments/bridge009/b9splits.py` regenerates `confirm_splits.json` deterministically.

## 3. New subjects (Fig. 1B fresh splits and leave-one-subject-out, Fig. 1C)

```bash
modal run experiments/bridge009/b9confirm.py --sets C1a,C1b --methods ours,mel_ridge,mel_mlp
modal run experiments/bridge009/b9nb.py --sets C1a,C1b  # NeuroBOLT's released code, unmodified (GPU)
modal run experiments/bridge009/b9c2.py                 # NeuroBOLT's intra-scan protocol (Fig. 2C)
```

## 4. External dataset ds003768 (Fig. 1B external site and zero-shot)

```bash
modal run experiments/bridge009/b9ext.py --stage eeg    # artifact cleaning, alignment to fMRI volumes
modal run experiments/bridge009/b9ext.py --stage fmri   # motion correction, registration, DiFuMo-64 ROI series
modal run experiments/bridge009/b9ext.py --stage feat   # CABLE / MEL features
modal run experiments/bridge009/b9c3.py                 # CABLE and MEL, subject-grouped CV + zero-shot
modal run experiments/bridge009/b9nb3.py --prep && modal run experiments/bridge009/b9nb3.py     # NeuroBOLT in-dataset
modal run experiments/bridge009/b9nbzs.py --prep && modal run experiments/bridge009/b9nbzs.py   # NeuroBOLT zero-shot
```

## 4b. Second external dataset ds000116 (full paper)

```bash
modal run experiments/bridge009/b9ds116.py --stage eeg  # BCG removal, resampling (then --stage fmri, --stage feat3)
python experiments/bridge009/b9splits4.py               # 6 subject-grouped folds -> results/c4_folds.json (committed)
modal run experiments/bridge009/b9c4.py                 # CABLE and MEL, within-dataset + zero-shot (TR 2.0)
modal run experiments/bridge009/b9nb4.py --prep && modal run experiments/bridge009/b9nb4.py       # NeuroBOLT in-dataset
modal run experiments/bridge009/b9nbzs4.py --prep && modal run experiments/bridge009/b9nbzs4.py   # NeuroBOLT zero-shot
python experiments/bridge009/b9analyze4.py              # -> results/c4_summary.json
```

## 5. Data efficiency, development ablations, reverse direction

```bash
modal run experiments/bridge009/b9eff.py                # Fig. 2B
modal run experiments/bridge009/b9dev.py --batch k1     # nested LOSO over the 17 development subjects (Fig. 2A);
                                                        #   --batch picks a set of configs from BATCHES (k1: raw
                                                        #   spectra, fa / ea / ea2: alignment variants), --ens scores
                                                        #   an equal-weight ensemble of evaluated configs
modal run experiments/bridge009/b9mel.py                # MEL variants in the same folds
modal run experiments/bridge009/b9mlp.py                # nonlinear readouts: MLP
modal run experiments/bridge009/b9gbm.py                # nonlinear readouts: gradient-boosted trees
modal run experiments/bridge009/b9fm.py                 # frozen LaBraM embeddings as features (optional families:
                                                        #   b9feat3.py, b9phys.py)
modal run experiments/bridge008/b8rev.py                # fMRI -> EEG band power, leave one subject out
modal run experiments/reverse_controls/revctl.py        # global-signal controls and circular-shift null
modal run experiments/bridge009/b9shift.py              # oracle timing shifts (diagnostic)
modal run experiments/bridge009/b9intra.py --scope dev  # per-scan calibration (diagnostic)
modal run experiments/bridge009/b9tstack.py             # stacking of member predictions (development)
```

The full development log (every configuration tried, including failures) is `experiments/bridge009/results/dev_log.jsonl`.

## 5b. Registered fMRI-to-EEG benchmark (full paper)

```bash
modal run experiments/bridge010/b10prep.py
modal run experiments/bridge010/b10run.py --sets S1,S2,S3 --methods ours,mlp,tcn,gru,transformer,transcoder
cd experiments/bridge010 && python b10analyze.py        # -> results/b10_summary.json
```

The values of the ablations in Fig. 2A are in `figures/make_fig_data.py` of the first repository, https://github.com/UnnatPar/CABLE.

## 6. Scores, statistics and figures

Download NeuroBOLT's per-scan predictions from the volume so that files sit at
`experiments/bridge009/results/<dir>/<split>__<roi>.json`:

```bash
modal volume get cable-data bridge009/nb_confirm experiments/bridge009/results/nb_preds
modal volume get cable-data bridge009/nb_c3      experiments/bridge009/results/nb_c3_preds
modal volume get cable-data bridge009/nb_zs      experiments/bridge009/results/nb_zs_preds
```

Then:

```bash
python experiments/bridge009/b9analyze.py   # tables, paired sign-flip tests, CIs -> results/confirm_summary.json
```

The score files are committed under `experiments/bridge009/results/` and `experiments/bridge008/results/`. The programs that draw the figures are in the first repository.

## Repository layout

```
protocols/                  the evaluation plan with its time-stamped amendments, and the development/confirmation record
experiments/bridge003-008/  shared library and NeuroBOLT feature extraction; reverse direction (b8rev.py)
experiments/bridge009/      CABLE (b9lib.py, b9confirm.py), MEL reimplementation, NeuroBOLT re-runs,
                            external dataset, analysis; results/ holds the scores used in the paper
experiments/bridge010/      registered fMRI -> EEG benchmark (ridge vs MLP, TCN, GRU, Transformer, transcoder)
experiments/reverse_controls/  controls for the fMRI -> EEG result
```
