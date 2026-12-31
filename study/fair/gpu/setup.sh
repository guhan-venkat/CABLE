#!/bin/bash
# environment for UnEBOLT (their pinned versions) and for our own network code, on one A10G machine
set -x
sudo mkdir -p /data && sudo chown ubuntu /data; mkdir -p /data/logs /data/rivals /data/evidence
curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH
( cd /data/rivals && git clone -q https://github.com/neurdylab/UnEBOLT.git && cd UnEBOLT && git checkout -q 09a3828 && git log -1 --format=%H ) &
( cd /data/rivals && git clone -q https://github.com/ycq091044/BIOT.git && cd BIOT && git checkout -q d138e32 && git log -1 --format=%H ) &
( mkdir -p /data/ck && curl -fsSL -o /data/ck/labram-base.pth https://raw.githubusercontent.com/935963004/LaBraM/main/checkpoints/labram-base.pth; ls -l /data/ck ) &
( uv venv -q --python 3.9 /data/une && uv pip install -q --python /data/une/bin/python --index-url https://download.pytorch.org/whl/cu118 torch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 && \
  uv pip install -q --python /data/une/bin/python numpy==1.23.5 pandas==1.5.3 einops==0.4.0 scipy==1.10.0 mne==1.3.1 scikit-learn==1.2.2 huggingface_hub==0.21.4 pyyaml==6.0 timm==0.6.12 tensorboardX matplotlib==3.7.1 h5py eeglabio==0.0.3 openpyxl requests tqdm "setuptools<70" && \
  uv pip install -q --python /data/une/bin/python --no-deps linear-attention-transformer==0.19.1 local-attention==1.4.4 linformer==0.2.3 product-key-memory==0.1.10 axial-positional-embedding==0.2.1 && echo UNE_ENV_OK ) &
( uv venv -q --python 3.12 /data/env && uv pip install -q --python /data/env/bin/python torch numpy scipy scikit-learn mne pandas pymatreader h5py eeglabio joblib threadpoolctl && echo ENV_OK ) &
wait; echo SETUP_DONE
