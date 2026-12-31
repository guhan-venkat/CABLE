"""Predictions, truth and small results in one folder, because the machine ends.   python pack.py RUNDIR OUTDIR
predictions.npz: for every arm (rest, all, chk) P (recordings x 86 volumes x 66 signals, 16-bit), the recording names, the pairs that were scored; truth (36 runs x 86 x 66, volumes 12 to 97, mean 0, SD 1), run names, signal names, stimulus course of every person.
tables.json: the numbers of REPORT.md in one place."""
import json, shutil, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
D, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True); o = {}; ppl = sorted({S.person(n) for n in S.CHK})
for a in ("rest", "all", "chk"):
    N = [np.load(f) for f in sorted((D / a).glob("N_f?.npz"))]; assert len(N) == 6, a; o[f"recordings_{a}"] = np.concatenate([z["test"] for z in N]).astype(str); o[f"P_{a}"] = np.concatenate([z["P"] for z in N]).astype(np.float16); o[f"pairs_{a}"] = np.array([[str(r), str(n)] for z in N for r, n in zip(z["pair_rec"], z["pair_run"])]); names = N[0]["names"]
T = np.stack([S.truth(n)[0] for n in S.CHK]); np.savez_compressed(O / "predictions.npz", **o, truth=T.astype(np.float16), truth_runs=np.array(S.CHK), signals=names, stimulus=np.stack([S.stim(p) for p in ppl]).astype(np.float16), people=np.array(ppl))
# read back: the main number must come out of the packed file
z = np.load(O / "predictions.npz"); names = [str(n) for n in z["signals"]]; rec = [str(r) for r in z["recordings_rest"]]; run = [str(r) for r in z["truth_runs"]]; c = S.seven(names)[0]; d = {}
for r, n in z["pairs_rest"]:
    if S.kind(r) == "out" and not S.version(r): d.setdefault(S.person(r), []).append(float(np.corrcoef(z["P_rest"][rec.index(r)][:, c].astype(float), z["truth"][run.index(n)][:, c].astype(float))[0, 1]))
print("main number from the packed file", round(float(np.mean([np.mean(v) for v in d.values()])), 4), "people", len(d), "MB", round((O / "predictions.npz").stat().st_size / 1e6, 1))
for f in ("results.json", "people.csv", "cycle.csv", "map.csv"): shutil.copy(D / "score" / f, O / f)
for f in ("regions_rest", "regions_all", "regions_chk", "after_rest", "after_all", "after_chk", "after2_rest", "after3_rest", "after4_rest", "after4_chk", "after5_rest", "after5_chk", "explore", "slow", "coupling", "restcheck", "restcheck_path", "timezero"): shutil.copy(D / f"{f}.json", O / f"{f}.json")
for f in ("all_regions_rest", "all_regions_chk", "real_response"): shutil.copy(D / f"{f}.csv", O / f"{f}.csv")
shutil.copy("/data/outside/eeg_check.json", O / "eeg_check.json"); print(sorted(p.name for p in O.iterdir()))
