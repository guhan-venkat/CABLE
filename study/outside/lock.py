"""Lock: time and checksums of the protocol, the code and the inputs, before any prediction is compared with any fMRI.   python lock.py       writes LOCK.txt here and /data/outside/LOCK.txt; refuses if a lock exists"""
import datetime, hashlib, sys; from pathlib import Path
H = Path(__file__).resolve().parent; D = Path("/data/outside"); O = D / "LOCK.txt"; assert not O.exists(), "already locked"; sha = lambda b: hashlib.sha256(b).hexdigest()
L = [f"locked {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M:%S} UTC, before any prediction from any EEG was compared with any fMRI"]
F = [H / "PROTOCOL_outside.md"] + sorted([*H.glob("*.py"), *H.glob("runs*.*"), *(H / "lib").rglob("*.py")]); L += [f"{sha(f.read_bytes())}  {f.relative_to(H)}" for f in F]
for n, g in dict(cache3="the feature files of /data/outside/cache3", cache3n="the feature files of /data/outside/cache3n (flicker notched)", eeg="the cleaned EEG files of /data/outside/eeg").items(): f = sorted((D / n).glob("nat*.npz")); L.append(f"{sha(''.join(sha(x.read_bytes()) for x in f).encode())}  {g}: {len(f)} files (SHA-256 of their SHA-256 sums in the order of names)")
O.write_text("\n".join(L) + "\n"); (H / "LOCK.txt").write_text("\n".join(L) + "\n"); print(L[0], len(L) - 1, "sums")
