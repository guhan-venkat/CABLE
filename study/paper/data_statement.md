# Data availability and ethics (draft)

Covers the four sets in the locked protocol (`jne/PROTOCOL.md`). Every fact is in `jne/scale/PROVENANCE.md`.

## Data availability

All EEG-fMRI data analysed here are public. The NeuroBOLT resting-state data are at
https://huggingface.co/datasets/NeurdyLab/NeuroBOLT (Apache-2.0). The rest and sleep data are OpenNeuro ds003768, version
1.0.13 (https://doi.org/10.18112/openneuro.ds003768.v1.0.13; CC0). The oddball data are OpenNeuro ds000116 (PDDL); the EEG
comes from OpenfMRI release 1.0.0 (https://legacy.openfmri.org/dataset/ds000116/). The UCL resting-state data are at
https://osf.io/94c5t (Clayden, Deligianni and Pernet; CC BY 4.0); our changes to them are described in Methods.

## Ethics

This study analysed public data and collected none. Each source study reports approval and consent. NeuroBOLT: written
informed consent; protocols approved by the Institutional Review Boards of Vanderbilt University and NIH. ds003768:
informed written consent; approved by the Institutional Review Board at the Pennsylvania State University
(STUDY00005969 and STUDY00015305). ds000116: informed consent following the protocol of the Columbia University
Institutional Review Board. UCL: informed written consent; approved by the UCL Research Ethics Committee (project
4290/001).

## Acquisition (for Methods)

| | NeuroBOLT | ds003768 | ds000116 | UCL |
|---|---|---|---|---|
| People (female) | 22 (12) | 33 (16) | 17 (6) | 16 (not reported) |
| Age, years | 35.2 ± 16.9 | 22.1 ± 3.2 | 20-40, mean 27.7 | 32.8 ± 8.1 (original 17) |
| State | rest, eyes closed | rest, eyes open or closed at will (about 25% open); sleep | auditory and visual oddball | rest, eyes open, fixation |
| Runs per person | 1 or 2 of 20 min | 2 rest of 10 min; several sleep of 15 min | 6 of 5.7 min | 1 of 10.8 min |
| Scanner | 3 T Philips | 3 T Siemens Prisma Fit | 3 T Philips Achieva | 1.5 T Siemens Avanto |
| TR, s | 2.1 | 2.1 | 2.0 | 2.16 |
| TE, ms (echoes) | 13, 31, 49 (3) | 25 (1) | 25 (1) | 30 (1) |
| Voxel, mm | 3 × 3 × 3, 1 gap | 3 × 3 × 4 | 3 × 3 × 4 | 3.3 × 3.3 × 4 |
| EEG system | BrainAmps MR, 32 channels | BrainAmp, 32 channels | custom, 43 bipolar pairs | BrainCap MR, 64 channels |
| Reference | FCz | FCz | re-referenced from bipolar pairs (34 channels) | FCz |
| Sampling, Hz (recorded; released) | 5000; 250 | 5000; 5000 | 1000; 1000 | 5000; 5000 and 250 |
| State of released data | cleaned EEG; fMRI region series | raw | EEG raw and without gradient artifact; raw images | raw and cleaned EEG; raw images |

## Add only if the set stays in the paper

Data availability:

- ds006040: OpenNeuro ds006040, version 1.0.2 (https://doi.org/10.18112/openneuro.ds006040.v1.0.2; CC0).
- ds002739: https://doi.org/10.18112/openneuro.ds002739.v1.0.0 (CC0).
- ds002336: https://doi.org/10.18112/openneuro.ds002336.v2.0.2 (CC0).
- ds005795: https://doi.org/10.18112/openneuro.ds005795.v1.0.0 (CC0). Acknowledgements: "Data was provided by the human
  brain imaging group of the Combinatorial NeuroImaging (CNI) core facility at the Leibniz Institute for Neurobiology (LIN)
  Magdeburg."
- NINDS set: https://doi.org/10.6084/m9.figshare.28225415.v3 (CC BY 4.0).
- 7 T set: https://doi.org/10.5281/zenodo.15781280 (CC BY-NC-SA 4.0).
- NATVIEW: https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html (CC BY 4.0).

Ethics (approval body; all report informed consent):

- ds006040: Institutional Review Board of Sungkyunkwan University (written consent).
- ds002739: College of Science and Engineering Ethics Committee, University of Glasgow (CSE01355).
- ds002336: Comité de Protection des Personnes "Ouest V", Rennes (written consent).
- ds005795: ethics committee of the University of Magdeburg (written consent).
- NINDS set: Institutional Review Boards of the National Institutes of Health and Vanderbilt University (written consent).
- 7 T set: ethics committee KEK Bern and Swissmedic (written consent).
- NATVIEW: Institutional Review Board of the Nathan Kline Institute, 941632 (written consent).
