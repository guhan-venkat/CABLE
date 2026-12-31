set -e
R=/data; export PATH=$HOME/.local/bin:$PATH; command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
uv venv -q --allow-existing --python 3.10 "$R/nbenv"
uv pip install -q --python "$R/nbenv/bin/python" numpy==1.24.3 pandas==2.0.3 scipy==1.10.1 mne==1.4.2 eeglabio==0.0.3 h5py einops openpyxl typing_extensions sympy networkx jinja2 filelock
uv pip install -q --python "$R/nbenv/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.0.1
[ -d "$R/nbrepo" ] || git clone -q https://github.com/soupeeli/NeuroBOLT.git "$R/nbrepo"; git -C "$R/nbrepo" checkout -q b51b966516a9b0c0a87e6ee6a7b997101a443394
uv venv -q --allow-existing --python 3.9 "$R/uneenv"
uv pip install -q --python "$R/uneenv/bin/python" numpy==1.23.5 pandas==1.5.3 scipy==1.10.0 mne==1.3.1 eeglabio==0.0.3 huggingface_hub==0.21.4 pyyaml==6.0.1 h5py einops openpyxl typing_extensions sympy networkx jinja2 filelock "setuptools<70"
uv pip install -q --python "$R/uneenv/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.0.0
[ -d "$R/unerepo" ] || git clone -q https://github.com/neurdylab/UnEBOLT.git "$R/unerepo"; git -C "$R/unerepo" checkout -q 09a382897b85820854ddd4e47a1f851fa43d32d9
uv pip install -q --python "$R/env/bin/python" --index-url https://download.pytorch.org/whl/cpu torch
echo ENVS_DONE
