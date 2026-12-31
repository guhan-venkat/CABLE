"""Every comparison between models in the paper, recomputed from the result of every participant in study/results."""
import json
import subprocess
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "study" / "results"


def flat(x, name=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{name}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{name}/{i}")
    else:
        yield name, x


def test_numbers():
    new = RESULTS / "numbers_recomputed.json"
    try:
        subprocess.run([sys.executable, str(RESULTS.parent / "paper" / "paper_numbers.py"), str(RESULTS), str(new)], check=True, stdout=subprocess.DEVNULL)
        a, b = (dict(flat(json.loads(f.read_text()))) for f in (RESULTS / "numbers.json", new))
    finally:
        new.unlink(missing_ok=True)
    assert a.keys() == b.keys() and len(a) > 1000
    wrong = [k for k in a if a[k] != b[k] and not (isinstance(a[k], (int, float)) and isinstance(b[k], (int, float)) and abs(a[k] - b[k]) < 2e-6)]
    assert not wrong, wrong[:20]
