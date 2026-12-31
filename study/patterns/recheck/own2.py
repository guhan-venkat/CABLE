"""Power relative to the mean of all bands, and power against the average of the 26 channels, with the windows of own.py.   python own2.py nb|rest OUT.npz [PROCS]"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np, own
D = own.D[own.D > 1.6]
def scan(a):
    set_, run, P = a; x, fs, trig, Y, cols = (own.load_nb if set_ == "nb" else own.load_rest)(run); n = min(len(trig), len(Y)); vol = np.arange(12, n); S = np.c_[own.seven(Y[:n], cols)[vol], P["cable"]]; Z = np.zeros((2, 14, 572, len(D)), np.float32); xa = x - x.mean(0)
    for q, d in enumerate(D):
        p, ok = own.power(x, fs, trig, vol, d); r = p.reshape(len(vol), 26, 22); r = (r - r.mean(2, keepdims=True)).reshape(len(vol), -1); Z[0, :, :, q] = own.r_to_z(S[ok], r[ok]); p, ok = own.power(xa, fs, trig, vol, d); Z[1, :, :, q] = own.r_to_z(S[ok], p[ok])
    al = own.power(x, fs, trig, vol, 1.05 + 2.)[0].reshape(len(vol), 26, 22); po = [own.CH.index(c) for c in "P3 P4 O1 O2 P7 P8 Pz POz Oz".split()]; return run, Z, float(np.nanmean(al[:, po][:, :, 4:6]) - np.nanmean(al[:, po][:, :, 1:3])), np.nanmean(al, 0)
if __name__ == "__main__":
    import multiprocessing as mp
    set_, out = sys.argv[1:3]; t0 = time.time(); P = own.predictions(set_); runs = sorted(r for r in P if "cable" in P[r]); J = [(set_, r, P[r]) for r in runs]; k = int(sys.argv[3]) if len(sys.argv) > 3 else 1; it = map(scan, J) if k == 1 else mp.get_context("spawn").Pool(k).imap(scan, J); got = []
    for o in it: got.append(o); print(o[0], f"{time.time() - t0:.0f}s", flush=True)
    np.savez(out, runs=np.array([g[0] for g in got]), D=D, Z=np.stack([g[1] for g in got]), alert=np.array([g[2] for g in got]), spectrum=np.stack([g[3] for g in got])); print("OWN2_DONE", f"{time.time() - t0:.0f}s")
