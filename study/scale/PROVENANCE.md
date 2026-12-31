# Data sets: facts, licences and ethics

Checked 2026-12-29 against the sources linked in each section. "Not found" means the sources opened do not say it.
Quotes are word for word. "Sharing derived data" is our reading of the licence, not a statement by the authors.

## Summary

| Data set | People | Version | Licence | Share features, predictions, region series? | Ethics body | In `paper_full/main.tex` |
|---|---|---|---|---|---|---|
| NeuroBOLT rest | 22 | Hugging Face commit dcec0d2; no DOI | Apache-2.0 | Yes, with the licence and notices, changes stated | IRBs of Vanderbilt University and NIH | yes |
| OpenNeuro ds003768 | 33 | 1.0.13 | CC0 | Yes | IRB, Pennsylvania State University | yes |
| OpenNeuro ds000116 | 17 | OpenfMRI R1.0.0 (EEG), R2.0.0 (BIDS) | PDDL | Yes | IRB, Columbia University | yes |
| UCL rest, OSF 94c5t | 16 | data version 2; no DOI | CC BY 4.0 | Yes, with credit and changes stated | UCL Research Ethics Committee | no |
| OpenNeuro ds006040 (Korea) | 28 | 1.0.2 | CC0 | Yes | IRB, Sungkyunkwan University | yes |
| NATVIEW | 22 | no version, no DOI | CC BY 4.0 | Yes, with credit and changes stated | IRB, Nathan Kline Institute | yes |
| OpenNeuro ds002336 (XP1) | 10 | 2.0.2 | CC0 | Yes | ethics committee "Ouest V", Rennes | yes |
| OpenNeuro ds002338 (XP2) | 17 | 2.0.2 | CC0 | Yes | IRB (not named) | no |
| NINDS set, figshare 28225415 | 17 used | 3 | CC BY 4.0 (DataCite record) | Yes, with credit and changes stated | IRBs of NIH and Vanderbilt University | yes |
| OpenNeuro ds005795 (MULTI-CLARID) | 34 | 1.0.0 | CC0 | Yes | ethics committee, University of Magdeburg | yes |
| OpenNeuro ds002739 | 24 | 1.0.0 | CC0 | Yes | ethics committee, University of Glasgow | yes |
| 7T, Zenodo 15781280 | 8 | v1 | CC BY-NC-SA 4.0 | Only non-commercially, with credit, under the same licence | ethics committee KEK Bern; Swissmedic | yes, not cited |
| CineBrain | 6 | Hugging Face commit 269ca8b; no DOI | Apache-2.0 (TV stimulus is copyrighted) | Signals: yes. Video or audio: no | "the appropriate ethics committee" (not named) | no |

Licence links: CC0 https://creativecommons.org/publicdomain/zero/1.0/ ; CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ ;
CC BY-NC-SA 4.0 https://creativecommons.org/licenses/by-nc-sa/4.0/ ; PDDL https://opendatacommons.org/licenses/pddl/1-0/ ;
Apache-2.0 https://www.apache.org/licenses/LICENSE-2.0

## What we do to the images

- ds003768, ds000116 (`jne/fmri/fmri2.py`): slice timing (AFNI 3dTshift); two-pass rigid realignment (3dvolreg); EPI to T1
  (ANTs rigid) and T1 to MNI152NLin2009cAsym (ANTs SyN); DiFuMo-64 maps and brain mask moved into EPI space; 3 mm
  smoothing; 6 motion parameters, their differences and polynomials 0 to 4 removed in one regression.
- UCL (`jne/ucl/provenance.json`): the same registration and regression; first five volumes left out of every fit and
  filled with volume 5; no slice timing correction, because the slice order is not given. TR 2.16 s is used (the NIfTI
  headers give 0.072 s).
- NeuroBOLT: no image processing by us; the released region series are used.
- Exclusion rule (`jne/PROTOCOL.md`): maximum framewise displacement above 3 mm or mean above 0.5 mm.
- Other sets: recipes differ by set (`jne/notes/pooled_data_rebuild.md`, sections 2 and 4).
- Our study analyses public data only and collects none.

## 1. NeuroBOLT resting-state EEG-fMRI

Sources: paper https://arxiv.org/abs/2410.05341 (v3, appendix D); data card https://huggingface.co/datasets/NeurdyLab/NeuroBOLT ;
code https://github.com/soupeeli/NeuroBOLT ; UnEBOLT https://proceedings.mlr.press/v315/li26g.html and
https://github.com/neurdylab/UnEBOLT .

- **Hosted:** Hugging Face, `NeurdyLab/NeuroBOLT`, open download. The code README says "Our dataset is publicly available" there.
- **People:** 22 (12 female), mean age 35.23 +/- 16.86. Age range: not found.
- **State:** rest, eyes closed.
- **Scans:** 29 (7 people have two); 575 volumes each, about 20 min. 24 volunteers were recorded; scans with artifacts were dropped.
- **MRI:** 3 T Philips. Multi-echo gradient-echo EPI, 3 echoes (13, 31, 49 ms), TR 2.1 s, 3 x 3 x 3 mm, 1 mm slice gap,
  30 axial slices, matrix 96 x 96.
- **EEG:** 32-channel MR-compatible system (BrainAmps MR, Brain Products), 10-20, reference FCz, 5 kHz. Released `.set`
  file checked (sub01-scan01): 250 Hz, 32 channels, of which 26 scalp, 2 EOG, 3 EMG, 1 ECG.
- **Done by the authors:** EEG gradient and heartbeat artifacts reduced in BrainVision Analyzer 2, downsampled to 250 Hz.
  fMRI slice timing, motion correction, multi-echo ICA (tedana), MNI152, trends to 4th order removed, 3 mm smoothing.
  Released as DiFuMo-64 region series, not images. The card adds a 0.15 Hz low-pass and scaling by the 95th percentile.
- **The card disagrees with the file:** it says the EEG is at 200 Hz with 26 scalp channels only.
- **Version, DOI:** commit dcec0d2c7fb2e8902b54f5b0245e847667937ea4 (2025-10-22). DOI: none found.
- **Licence:** Apache-2.0 (card tag). The code repositories are GPL-3.0; that is the code, not the data.
- **Cite:** Li Y, Lou A, Xu Z, Zhang S, Wang S, Englot DJ, Kolouri S, Moyer D, Bayrak RG, Chang C. NeuroBOLT: Resting-state
  EEG-to-fMRI synthesis with multi-dimensional feature mapping. NeurIPS 2024.
- **Ethics (paper, appendix D):** "Written informed consent was obtained, and all protocols were approved by the
  Institutional Review Boards of Vanderbilt University and NIH."
- **Ethics (data card):** "Written informed consent obtained. Procedures approved by the Institutional Review Board (IRB)."
- UnEBOLT reuses these data. An ethics statement in its paper or README: not found.
- Approval number and consent to public sharing: not found.

## 2. OpenNeuro ds003768 (rest and sleep)

Sources: https://openneuro.org/datasets/ds003768 ; data paper https://doi.org/10.1016/j.dib.2023.109059
(https://pmc.ncbi.nlm.nih.gov/articles/PMC10060583/).

- **People:** 33 (17 male, 16 female), 22.1 +/- 3.2 years. Age range: not found.
- **State:** two 10-min rest runs, before and after a visual-motor task; several 15-min sleep runs. At rest the eyes were
  free: "participants were enabled to rest with their eyes either closed or open at will." "The proportion of time during
  the resting-state scans with eyes open or eyes closed is ∼25% or ∼75%, respectively."
- **Scans:** rest 286 volumes; sleep 429 volumes (`jne/notes/pooled_data_rebuild.md`, from the headers).
- **MRI:** 3 T Siemens Prisma Fit, 20-channel head coil. Single echo (TE 25 ms), TR 2.1 s, 3 x 3 x 4 mm, 35 slices.
- **EEG:** 32-channel BrainAmp (Brain Products) with EOG and ECG, 10-20, reference FCz, ground AFz, 5 kHz, 0-250 Hz.
- **Done by the authors:** raw EEG and images in BIDS; "The pre-processed EEG data were not provided". Sleep stages scored.
- **Version, DOI:** latest 1.0.13 (2026-01-06), https://doi.org/10.18112/openneuro.ds003768.v1.0.13 . The data paper
  describes 1.0.9.
- **Licence:** CC0.
- **Cite (dataset page):** Gu Y, Han F, Sainburg LE, Schade MM, Buxton OM, Duyn JH, Liu X. NeuroImage 2022;
  https://doi.org/10.1016/j.neuroimage.2022.119720 . And Gu Y, Sainburg LE, Han F, Liu X. Data in Brief 2023;
  https://doi.org/10.1016/j.dib.2023.109059 .
- **Ethics (data paper, "Ethics Statements"):** "All participants read and signed informed written consent before the
  beginning of the experiments. All the experimental procedures were approved by the Institutional Review Board at the
  Pennsylvania State University (protocol number: STUDY00005969 and STUDY00015305)."

## 3. OpenNeuro ds000116 (auditory and visual oddball)

Sources: https://openneuro.org/datasets/ds000116 (README) ; https://legacy.openfmri.org/dataset/ds000116/ ; paper
https://doi.org/10.1523/JNEUROSCI.2649-13.2013 (https://pmc.ncbi.nlm.nih.gov/articles/PMC3850042/).

- **People:** 17 (6 female, 11 male), 20-40 years, mean 27.7.
- **State:** oddball target detection with button press, auditory and visual. Eyes open or closed: not stated.
- **Scans:** 6 runs each (3 per task), 170 volumes, 5.7 min.
- **MRI:** 3 T Philips Achieva, single-channel head coil (README). Single echo (TE 25 ms), TR 2 s, 3 x 3 x 4 mm, 32 slices,
  no gap.
- **EEG:** custom MR-compatible system, bipolar cap, 36 electrodes as 43 bipolar pairs, 1000 Hz, clock locked to the scanner.
  The re-referenced file has 34 EEG channels. Its reference is computed from the bipolar pairs.
- **Done by the authors:** `EEG_rereferenced.mat`: gradient artifacts removed, standard filtering, noisy pairs dropped,
  re-referenced; heartbeat artifact remains.
- **Version, DOI:** EEG only in OpenfMRI release 1.0.0 (2014). BIDS images: release 2.0.0 (2016), also on OpenNeuro. DOI:
  none.
- **Licence:** PDDL (legacy OpenfMRI page). The OpenNeuro record gives no licence.
- **Cite (legacy page):** the study, plus "This data was obtained from the OpenfMRI database. Its accession number is
  ds000116". Study: Walz JM, Goldman RI, Carapezza M, Muraskin J, Brown TR, Sajda P. J Neurosci 2013;33:19212-19222.
- **Ethics (paper):** "All subjects gave informed consent following the protocol of the Columbia University Institutional
  Review Board."
- Consent to public sharing: not found. Whether consent was written: not stated.

## 4. UCL resting-state EEG-fMRI (OSF 94c5t)

Sources: https://osf.io/94c5t (README, licence); papers https://doi.org/10.1371/journal.pone.0153404 and
https://doi.org/10.3389/fnins.2014.00258 ; `jne/ucl/provenance.json`.

- **People:** 16. The README describes the original 17: 11 male, 6 female, 32.84 +/- 8.13 years; subject 41, a duplicate,
  was removed in version 2. Sex and age of the 16: not found. Age range: not found.
- **State:** rest, eyes open on a white cross, asked to stay awake.
- **Scans:** one, 300 volumes, 10.8 min.
- **MRI:** 1.5 T Siemens Avanto, 12-channel coil. Single echo (TE 30 ms), TR 2.16 s, 3.3 x 3.3 x 4.0 mm (30 slices of 3 mm,
  1 mm gap), flip angle 75.
- **EEG:** 64-channel BrainCap MR with ECG, reference FCz, 5 kHz (README, corrected 2020-01-21). The PLoS ONE paper still
  says 1000 Hz.
- **Done by the authors:** raw EEG plus an export preprocessed in BrainVision Analyzer 2 (250 Hz); T1 images defaced; fMRI
  as acquired in NIfTI.
- **Version, DOI:** data version 2 (README, 2019 and 2020 notes). DOI: none registered on OSF.
- **Licence:** CC BY 4.0 (OSF licence field: "CC-By Attribution 4.0 International").
- **Cite (README: "Please cite the articles below"):** Deligianni F, Carmichael DW, Zhang GH, Clark CA, Clayden JD.
  PLoS ONE 2016;11:e0153404. Deligianni F, Centeno M, Carmichael DW, Clayden JD. Front Neurosci 2014;8:258.
- **Ethics (PLoS ONE 2016):** "Ethical approval was obtained from the UCL Research Ethics Committee (project ID:4290/001)
  and informed written consent was obtained from all subjects."
- **Ethics (Front Neurosci 2014):** "Ethical approval has been obtained from the UCL Research Ethics Committee (project
  ID:4290/001) and informed consent has been obtained from all subjects."
- An ethics statement in the README: not found. Consent to public sharing: not found.

## 5. OpenNeuro ds006040 (Sungkyunkwan University, Korea)

Sources: https://openneuro.org/datasets/ds006040 (README, `README_dataset.txt`, `Demographic_Information.tsv`, sidecars).
A data paper: not found.

- **People:** 28 (16 female, 12 male), 19-42 years, mean 27.2 (from `Demographic_Information.tsv`, without sub-003). A
  29th, sub-003, stopped during the scan and is excluded. The dataset record says mean 27.34, which is the mean of all 29.
- **State:** rest eyes open and closed, checkerboard, sustained-attention task (gradCPT), imagery. We use eyes-closed rest.
- **Scans:** eyes-closed rest, one run; 190 volumes (6.3 min) in the header checked (sub-001). Other lengths not checked.
- **MRI:** 3 T Siemens Prisma, 64-channel head/neck coil. Single echo (TE 25 ms), TR 2 s, 3.5 x 3.5 x 3.5 mm, flip angle 73.
- **EEG:** 63 scalp channels plus ECG, BrainCap MR (Brain Products), reference FCz, 5 kHz.
- **Done by the authors:** derivatives with gradient and QRS artifacts removed (EEG) and preprocessed images in
  MNI152NLin2009cAsym; T1 defaced.
- **Version, DOI:** 1.0.2, https://doi.org/10.18112/openneuro.ds006040.v1.0.2
- **Licence:** CC0.
- **Cite:** no request found; cite the dataset DOI (Cha Y, Lee Y, Ji E, Han S, Min S, Kim H, Cho M, Lee HS, Park Y, Moon J-Y).
- **Ethics (dataset record):** "All experiments were conducted with the approval of the Institutional Review Board of
  Sungkyunkwan University (South Korea), and written informed consent was obtained from all participants prior to the
  experiment. Additionally, all participants' structural MRI images were defaced to ensure anonymity."

## 6. NATVIEW EEG-fMRI (FCP-INDI)

Sources: https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html ; paper https://doi.org/10.1038/s41597-023-02458-8 ;
files `s3://fcp-indi/data/Projects/NATVIEW_EEGFMRI/`.

- **People:** 22 (50% male), 23-51 years, mean 36.8.
- **State:** rest with eyes open (10 min), Inscapes, movies, checkerboard; up to two sessions.
- **MRI:** 3 T Siemens Trio, 12-channel coil. Single echo (TE 24.6 ms), TR 2.1 s, 3.469 x 3.469 x 3.33 mm, 38 slices.
- **EEG:** 64-channel BrainCap MR: 61 cortical, 2 EOG, 1 ECG; 5 kHz. Reference position: not found.
  Also eye tracking and respiration.
- **Done by the authors:** raw and preprocessed data; de-identified, faces removed.
- **Version, DOI:** none for the data.
- **Licence:** "Data and code are shared under the CC BY 4.0 license."
- **Cite:** Telesford QK et al. An open-access dataset of naturalistic viewing using simultaneous EEG-fMRI. Sci Data
  2023;10:554.
- **Ethics (paper):** "All research performed was approved by NKIs Institutional Review Board (IRB# 941632). Prior to the
  experiment, written informed consent was obtained from all participants."
- **Sharing consent (project page):** the release holds "the 22 subjects for whom explicit consent for open-science sharing
  of data was obtained."

## 7. OpenNeuro ds002336 (XP1) and ds002338 (XP2), neurofeedback

Sources: https://openneuro.org/datasets/ds002336 ; https://openneuro.org/datasets/ds002338 ; data paper
https://doi.org/10.1038/s41597-020-0498-3 ; XP1 study https://doi.org/10.3389/fnhum.2017.00193 .

- **People:** XP1 10 (2 female), 19-39 years. XP2 17 with data (8 female), 26-66 years.
- **State:** right-hand motor imagery and neurofeedback in 20 s rest and task blocks. Eyes open (the task is visual); no
  explicit statement found.
- **Scans:** XP1 motor localizer, imagery before and after, three feedback runs. XP2 imagery before and after and three
  feedback runs.
- **MRI:** 3 T Siemens Verio, 12-channel coil. Single echo. XP1: TE 23 ms, TR 2 s, 2 x 2 x 4 mm, 32 slices, no gap.
  XP2 (header of sub-xp201): TR 1 s, 2 x 2 x 4 mm, 16 slices, so only part of the brain.
- **EEG:** 64-channel MR-compatible (Brain Products): 63 EEG plus ECG, reference FCz, ground AFz, 5 kHz.
- **Done by the authors:** derivatives with gradient and heartbeat artifacts removed, 200 Hz, 50 Hz low-pass.
- **Version, DOI:** 2.0.2 for both; https://doi.org/10.18112/openneuro.ds002336.v2.0.2 ,
  https://doi.org/10.18112/openneuro.ds002338.v2.0.2
- **Licence:** CC0.
- **Cite:** Lioi G, Cury C, Perronnet L, Mano M, Bannier E, Lécuyer A, Barillot C. Sci Data 2020;7:173. Methods:
  Perronnet L et al. Front Hum Neurosci 2017;11:193.
- **Ethics (data paper, both sets):** "All experiments were performed according to the Helsinki declaration and under
  approval by the Institutional Review Board." "All participants signed an informed consent after having been informed
  about the experimental procedure. Only 27 of them signed the consent to publish their anonymized data, and were therefore
  included in the public datasets"
- **Ethics (XP1 study, 2017):** "All subjects gave written informed consent in accordance with the Declaration of Helsinki.
  The protocol was approved by the Comité de Protection des Personnes “Ouest V” Rennes."

## 8. NINDS multi-echo set (figshare 28225415; our notes call it NIMH)

Source: https://doi.org/10.6084/m9.figshare.28225415.v3 (description); licence from
https://api.datacite.org/dois/10.6084/m9.figshare.28225415.v3 .

- **Where:** "Data were collected in the Advanced MRI Section of the NINDS, NIH." The dataset title says "NIMH".
- **People:** three overlapping groups: rest 11 (6 female, mean 25.9), breathing task 6 (4 female, mean 30.5), button task
  12 (6 female, mean 25.6), all right-handed. We use 17 (project notes). Age range: not found.
- **State:** rest with eyes closed (15 scans); cued deep breath (9 scans); cued button press.
- **Scans:** rest 700 volumes (24.5 min); breathing 400-435 volumes.
- **MRI:** 3 T Siemens Prisma, 64-channel head/neck coil. 3 echoes (13.0, 29.4, 45.7 ms), TR 2.1 s, 3 mm isotropic, flip 75.
- **EEG:** 32-channel MR-compatible, 5 kHz, referenced to FCz. Pulse and respiration recorded.
- **Done by the authors:** EEG gradient subtraction, heartbeat template and ICA; images raw.
- **Version, DOI:** version 3, DOI above.
- **Licence:** CC BY 4.0 in the DataCite record. The figshare API returns an empty licence field.
- **Cite:** Bolt T (2025). NIMH Simultaneous EEG-FMRI Dataset Supporting the Manuscript 'Autonomic physiological coupling of
  the global fMRI signal'. figshare. The description refers acquisition details to Goodale et al. 2021 (not opened).
- **Ethics:** "All subjects provided written informed consent, and human subjects protocols were approved by the
  Institutional Review Boards of the National Institutes of Health and Vanderbilt University." (In the resting-state
  paragraph; no separate sentence for the two task groups was found.)

## 9. OpenNeuro ds005795 (MULTI-CLARID)

Source: https://openneuro.org/datasets/ds005795 (README, sidecars).

- **People:** 34 (11 female, 23 male), 18-36 years. We use 32.
- **State:** auditory category learning (about 27 min, eyes on a cross) and 10 min rest, eyes closed.
- **MRI:** 3 T Philips Achieva dStream, 32-channel coil. Single echo (TE 30 ms), TR 2 s. Rest: 3 x 3 x 3 mm (0.3 mm gap), 37 slices.
  Learning task: 1.875 x 1.875 x 2 mm (0.2 mm gap), 58 slices. 300 rest and 816 task volumes (headers of sub-01).
- **EEG:** 63 head channels plus ECG, EOG, EMG, four carbon-wire loops; recorded at 5 kHz, released at 500 Hz. Reference:
  sidecar says "Unknown". Respiration and pulse.
- **Done by the authors:** BrainVision Analyzer 2.3: MR artifact correction, 0.3-125 Hz, 500 Hz, wire-loop correction.
- **Version, DOI:** 1.0.0, https://doi.org/10.18112/openneuro.ds005795.v1.0.0
- **Licence:** CC0.
- **Requested acknowledgement:** "Data was provided by the human brain imaging group of the Combinatorial NeuroImaging (CNI)
  core facility at the Leibniz Institute for Neurobiology (LIN) Magdeburg."
- **Ethics (README):** "was approved by the ethics committee of the University of Magdeburg, Germany. All participants gave
  written informed consent."

## 10. OpenNeuro ds002739 (perceptual decisions)

Sources: https://openneuro.org/datasets/ds002739 (README); paper https://doi.org/10.7554/eLife.38293 .

- **People:** 24, 20-32 years, right-handed. Sex: not found.
- **State:** visual motion discrimination with confidence rating (eyes on the display).
- **Scans:** two runs; 794 volumes each acquired, 771 in the released file checked.
- **MRI:** 3 T Siemens TIM Trio, 12-channel coil. Single echo (TE 30 ms), TR 2 s, 3 x 3 x 3 mm (0.3 mm gap), 32 slices.
- **EEG:** Brain Products, 64 scalp electrodes, recorded at 5 kHz, released at 1000 Hz. Reference between Fpz and Fz.
- **Done by the authors:** EEG gradient, eye and heartbeat correction, 0.5-40 Hz; images preprocessed (README: slice timing,
  motion, high-pass, 8 mm smoothing). No T1 image in the listing opened (a T1 map is there).
- **Version, DOI:** 1.0.0, https://doi.org/10.18112/openneuro.ds002739.v1.0.0 (earlier ds001512).
- **Licence:** CC0.
- **Cite:** no request found; Gherman S, Philiastides MG. eLife 2018;7:e38293.
- **Ethics (paper):** "The study was approved by the College of Science and Engineering Ethics Committee at the University of
  Glasgow (CSE01355) and informed consent, and consent to publish, was
  obtained from all participants."

## 11. 7 T set (Zenodo 15781280)

Sources: https://doi.org/10.5281/zenodo.15781280 (record, `data_info.txt`); paper https://doi.org/10.1162/IMAG.a.983 .

- **People:** 8 (4 male, 4 female), 28 +/- 4 years. Age range: not found.
- **State:** rest, eyes open on a cross. Several reported drowsiness.
- **Scans:** per cap one 8-min run at each resolution; 5 people also had a second cap.
- **MRI:** Siemens 7 T Terra, 32-channel receive coil. SMS gradient-echo EPI. 1.6 mm / TR 1.05 s; 0.8 mm / TR 3.52 s.
- **EEG:** 64-channel caps (adapted BrainCap MR; BrainCap MR7Flex), released at 200 Hz, 0.75-70 Hz. Reference of the
  released files: not checked.
- **Done by the authors:** EEG gradient, pulse, motion, blink and muscle cleaning; images motion and slice-timing corrected.
- **Version, DOI:** the record is v1 and gives no other version number; DOI above.
- **Licence:** CC BY-NC-SA 4.0.
- **Cite:** Sainz Martinez C, Wirsich J, Jäger C, Warbrick T, Vulliemoz S, Lemay M, Bastiaansen J, Wiest R, Jorge J.
  Imaging Neuroscience 2025, DOI above.
- **Ethics (paper):** "This study was approved by the local ethics committee (KEK Bern) and by the Swiss regulatory authority
  for medical devices (Swissmedic), and included a total of 17 healthy adults, sub-divided in two groups, who provided
  written informed consent before participating." The shared set is the first group of 8.

## 12. CineBrain

Sources: https://arxiv.org/abs/2503.06940 ; https://huggingface.co/datasets/Fudan-fMRI/CineBrain (card).

- **People:** 6 (2 male, 4 female), 21-26 years.
- **State:** watching episodes of a TV series with sound.
- **Scans:** 20 episodes each, 18 min per run, about 6 h per person.
- **MRI:** 3 T. Gradient-echo EPI, multiband 8, TR 0.8 s, TE 37 ms, 2 mm isotropic, flip 52. Scanner model: not found.
- **EEG:** 64-channel MR-compatible cap (GSN-HydroCel-64 layout) with ECG, 1000 Hz. Reference: not found.
- **Done by the authors:** fMRIPrep; processed EEG arrays; raw EEG and BIDS images also given.
- **Version, DOI:** commit 269ca8b534a95fd577aa682332d9ff319b454aea (2026-12-23). DOI: none found.
- **Licence:** Apache-2.0 (card tag). The episodes are a commercial TV series.
- **Cite:** Gao J, Liu Y, Yang B, Feng J, Fu Y. CineBrain, arXiv:2503.06940 (card: CVPR 2026).
- **Ethics (paper):** "Written informed consent was obtained, and the experimental protocol received approval from the
  appropriate ethics committee." The committee is not named.

## Open points

- NeuroBOLT: no DOI and no approval number. The card and the released file disagree on EEG rate and channels.
- ds000116: the licence is only on the retired OpenfMRI page.
- UCL: the approval statement is in the 2014 and 2016 papers on the same data, not in the data record.
- CineBrain: ethics body not named.
- 7 T: non-commercial and share-alike. This matters for any model or output built on it that a company would use.
- Consent to public sharing is stated only for NATVIEW and ds002336/ds002338 (and consent to publish for ds002739).
- A statement that every source study followed the Declaration of Helsinki cannot be made: it was found only for
  ds002336/ds002338.
