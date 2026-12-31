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


def same(a, b):
    """equal to six decimals. Two entries are empty (nan) in both files: the scans of the oddball data are too short for a score after minute 5"""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 2e-6 or (a != a and b != b)
    return a == b


def test_numbers():
    new = RESULTS / "numbers_recomputed.json"
    try:
        subprocess.run([sys.executable, str(RESULTS.parent / "paper" / "paper_numbers.py"), str(RESULTS), str(new)], check=True, stdout=subprocess.DEVNULL)
        a, b = (dict(flat(json.loads(f.read_text()))) for f in (RESULTS / "numbers.json", new))
    finally:
        new.unlink(missing_ok=True)
    assert a.keys() == b.keys() and len(a) > 1000
    wrong = [k for k in a if not same(a[k], b[k])]
    assert not wrong, wrong[:20]
