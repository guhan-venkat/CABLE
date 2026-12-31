"""Number of trainable weights of the two published networks, built with the authors' own function and the settings of our runs.
    python count_weights.py une|nb REPOSITORY [more options of the authors' main.py]
Read on 30 December 2026 (Python 3.10, torch 2.0.1, timm 0.6.12): UnEBOLT commit 09a3828, 65 outputs, 8,076,933 trainable of 8,076,959; NeuroBOLT commit b51b966, one output, default settings, 7,906,985 trainable of 7,907,011."""
import sys, os, json
which, repo = sys.argv[1], sys.argv[2]; os.chdir(repo); sys.path.insert(0, repo)
sys.argv = ["main.py"] + (["--nb_roi", "65", "--difumo_dim", "64"] if which == "une" else []) + sys.argv[3:]
import importlib, types
for m in ("tensorboardX", "pyhealth", "pyhealth.metrics", "openpyxl", "wandb"):
    try: importlib.import_module(m)
    except Exception: sys.modules[m] = types.ModuleType(m); sys.modules[m].SummaryWriter = object
import main as M
a = M.get_args(); a = a[0] if isinstance(a, tuple) else a; net = M.get_models(a)
print(json.dumps(dict(model=which, outputs=a.nb_roi, trainable=sum(p.numel() for p in net.parameters() if p.requires_grad), all=sum(p.numel() for p in net.parameters()))))
