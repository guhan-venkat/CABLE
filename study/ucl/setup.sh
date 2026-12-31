#!/bin/bash
# UCL set on an empty Linux machine (Ubuntu 22.04, 16 cores, 30 GB memory, 60 GB disk): programs, and the public files with their checksums.
#   bash setup.sh [ROOT]        ROOT is /data unless given; ../fmri/fmri2.py expects AFNI, atlas and transforms under /data
# Then, from this folder:
#   P=/data/env/bin/python; $P ucl.py eeg 6; $P ucl.py fmri 5; $P ucl.py feat 4          about 1, 7 and 8 minutes
#   /data/nbenv/bin/python netfiles.py /data/ucl                                         network files, NeuroBOLT's package versions
#   /data/uneenv/bin/python netarrays.py /data/unerepo /data/ucl                         network arrays, UnEBOLT's package versions
#   $P folds.py /data/ucl .
# Checks: checks.py, check_eeg.py, check_sides.py, check_netfiles.py, ../eeg/export_check.py. Heartbeat step: heartbeat/run.sh, its results in heartbeat/results.txt.
set -euo pipefail
R=${1:-/data}; [ -w "$R" ] || { sudo mkdir -p "$R"; sudo chown "$USER" "$R"; }; mkdir -p "$R"/{zip,raw/fMRI,tmp,atlas,ucl,afni}
command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }

# the versions the registered ds003768 pipeline runs with
uv venv -q --allow-existing --python 3.12 "$R/env"
uv pip install -q --python "$R/env/bin/python" numpy==2.2.6 scipy==1.15.3 mne==1.13.2 nibabel==5.3.2 nilearn==0.12.1 antspyx==0.6.1 pandas==2.3.3 eeglabio==0.0.3 scikit-learn pymatreader joblib threadpoolctl
# NeuroBOLT at the registered commit, with its versions
uv venv -q --allow-existing --python 3.10 "$R/nbenv"
uv pip install -q --python "$R/nbenv/bin/python" numpy==1.24.3 pandas==2.0.3 scipy==1.10.1 mne==1.4.2 eeglabio==0.0.3 h5py einops openpyxl typing_extensions sympy networkx jinja2 filelock
uv pip install -q --python "$R/nbenv/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.0.1
[ -d "$R/nbrepo" ] || git clone -q https://github.com/soupeeli/NeuroBOLT.git "$R/nbrepo"; git -C "$R/nbrepo" checkout -q b51b966516a9b0c0a87e6ee6a7b997101a443394
# UnEBOLT at the commit used in part B, with its versions
uv venv -q --allow-existing --python 3.9 "$R/uneenv"
uv pip install -q --python "$R/uneenv/bin/python" numpy==1.23.5 pandas==1.5.3 scipy==1.10.0 mne==1.3.1 eeglabio==0.0.3 huggingface_hub==0.21.4 pyyaml==6.0.1 h5py einops openpyxl typing_extensions sympy networkx jinja2 filelock "setuptools<70"
uv pip install -q --python "$R/uneenv/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.0.0
[ -d "$R/unerepo" ] || git clone -q https://github.com/neurdylab/UnEBOLT.git "$R/unerepo"; git -C "$R/unerepo" checkout -q 09a382897b85820854ddd4e47a1f851fa43d32d9
# two programs of AFNI (version 26.3.18 was used)
for f in 3dTshift 3dvolreg libmri.so libf2c.so; do [ -s "$R/afni/$f" ] || curl -fsSL --retry 3 -o "$R/afni/$f" https://afni.nimh.nih.gov/pub/dist/bin/linux_ubuntu_16_64/$f; done; chmod +x "$R"/afni/3d*

# the data: https://osf.io/94c5t, CC BY 4.0. A file that does not match its checksum stops the script
get() { [ -s "$R/zip/$2" ] || curl -fsSL --retry 5 -o "$R/zip/$2" "https://osf.io/download/$1/"; echo "$3  $R/zip/$2" | sha256sum -c -; }
get rmuje README.md 5d3efcc1a848c23904a7fc5e792b481bf482521b959301d02821d9966e5ad8c7
get vd5yz fMRI.zip 6bfee8ebe337889284b350b60c018700cfe791707eeffdda4fbc9285e899da85
get mx8ze EEG1.zip 7bacbd85487f93c3563caf0f7c23b5b9087119e5501ef62ab89b53ccbcaaa0bf
get 2zmup EEG2.zip d7ccdbabeb465b377e2188ab2e5128de3c6078f4103fdd452523eb41ddc91afa
"$R/env/bin/python" -I - "$R" <<'P'
import sys, zipfile
r = sys.argv[1]
for z in ("fMRI", "EEG1", "EEG2"):
    f = zipfile.ZipFile(f"{r}/zip/{z}.zip"); n = [m for m in f.namelist() if not m.startswith("__MACOSX") and not m.endswith((".DS_Store", "/"))]
    f.extractall(f"{r}/raw", n); print(z, len(n), "files")
P
ls "$R/raw/fMRI" | wc -l; echo SETUP_DONE
