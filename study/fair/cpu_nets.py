"""nets.py on processors: the same file, with the calls that name a graphics card turned into calls that do nothing. Single precision throughout (on the card: half precision inside the networks), no compilation.
    python cpu_nets.py NETS.PY --net ... (all options of nets.py)"""
import os, runpy, sys, torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
torch.Tensor.cuda = lambda s, *a, **k: s
torch.nn.Module.cuda = lambda s, *a, **k: s
class off(torch.autocast):
    def __init__(s, *a, **k): super().__init__("cpu", dtype=torch.bfloat16, enabled=False)
torch.autocast = off
torch.compile = lambda f, **k: f
torch.compiler.cudagraph_mark_step_begin = lambda: None
torch.cuda.empty_cache = lambda: None
sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name="__main__")
