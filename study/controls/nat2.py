"""Mean spectral and covariance matrices of NATVIEW's second day, for the arm `dayw` of arms.py (Part Z).    python nat2.py PROCS RUNS_USED.json
Reads the cleaned EEG of both days (/data/nat/eeg) and the rows that the features of that run call valid (/data/nat/cache3); writes WORK/cross/nat2/{person}/{run}.npz with ms, mv and, for othfix-like uses, S, V, ok."""
import json, os, sys; from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
sys.path[:0] = [str(Path(__file__).resolve().parent)] + os.environ.get("B9EXT", "/data/code/jne/natview/stub:/data/code/experiments/bridge009").split(":")
import numpy as np, eegs
D = Path(os.environ.get("NAT", "/data/nat"))
def one(a):
    who, n = a; out = eegs.WORK / "cross/nat2" / who / f"{n}.npz"
    if out.exists(): return n, "there"
    import b9ext
    e = np.load(D / f"eeg/{n}.npz"); assert float(e["sfreq"]) == 250; x = b9ext.vu26(e["eeg"].astype(np.float64) * 1e6, [str(k) for k in e["channels"]], 250.); assert list(b9ext.VU26) == eegs.COMMON
    valid = np.load(D / f"cache3/{n}.npz")["valid"].astype(bool); S, V = eegs.cross(x.astype(np.float32).astype(float), 250., len(valid)); ok = valid & np.isfinite(S[:, 0, 0]); ms, mv = eegs.means(S, V, ok)
    out.parent.mkdir(parents=True, exist_ok=True); np.savez(f"{out}.tmp.npz", ms=ms, mv=mv, ok=ok); os.replace(f"{out}.tmp.npz", out); return n, len(valid), round(float(ok.mean()), 3)
if __name__ == "__main__":
    import multiprocessing as mp
    u = json.load(open(sys.argv[2])); J = [(f"sub{int(p[3:]):02d}", r) for p, (_, d2) in u["days"].items() for r in u["runs"] if r.startswith(f"{p}-scan{d2}-")]; print(len(J), "runs of the second day,", len({p for p, _ in J}), "people", flush=True)
    with mp.get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for x in pool.imap_unordered(one, J): print(*x, flush=True)
    print("NAT2_DONE")
