"""Fix the protocol before the first score.   python lock.py        writes LOCK.txt: time (UTC) and SHA-256 of the protocol, the run list, all code and all feature files; refuses if a model result exists"""
import datetime, hashlib, sys
from pathlib import Path
H = Path(__file__).resolve().parent; D = Path("/data/nat"); old = [str(p) for p in D.glob("model*/**/*.npz")]; assert not old, f"there are model results already: {old[:3]}"; assert not (H / "LOCK.txt").exists(), "already locked"
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); L = [p for p in sorted(H.rglob("*")) if p.is_file() and p.suffix in (".py", ".md", ".json", ".csv") and p.name not in ("REPORT.md",) and "__pycache__" not in str(p)]
F = sorted((D / "cache3").glob("*.npz")); all_ = hashlib.sha256("".join(h(p) for p in F).encode()).hexdigest()
(H / "LOCK.txt").write_text(f"locked {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M:%S} UTC, before any model was fitted on NATVIEW\n" + "".join(f"{h(p)}  {p.relative_to(H)}\n" for p in L) + f"{all_}  the {len(F)} feature files of /data/nat/cache3 (SHA-256 of their SHA-256 sums in the order of names)\n"); print((H / "LOCK.txt").read_text())
