"""Read one array of an EEGLAB .set file (MATLAB v5, not compressed) as a memory map, without loading the rest."""
import struct, numpy as np
def fields(path):
    """top-level elements: name -> (class, dims, offset of real data, bytes, mi type). Only plain numeric arrays"""
    out = {}
    with open(path, "rb") as f:
        f.seek(0, 2); end = f.tell(); f.seek(128); p = 128
        while p + 8 <= end:
            f.seek(p); t, n = struct.unpack("<II", f.read(8)); q = p + 8
            if t == 15: p = q + n; out[f"_compressed_{p}"] = None; continue
            if t != 14: raise ValueError(f"type {t} at {p}")
            f.seek(q); h = f.read(min(n, 4096)); fl = struct.unpack("<I", h[8:12])[0]; cls = fl & 255; dt, dn = struct.unpack("<II", h[16:24]); dims = struct.unpack(f"<{dn // 4}i", h[24:24 + dn]); k = 24 + (dn + 7) // 8 * 8
            w = struct.unpack("<I", h[k:k + 4])[0]
            if w >> 16: nm = h[k + 4:k + 4 + (w >> 16)]; k += 8
            else: nn = struct.unpack("<I", h[k + 4:k + 8])[0]; nm = h[k + 8:k + 8 + nn]; k += 8 + (nn + 7) // 8 * 8
            nm = nm.decode()
            if 6 <= cls <= 15 and k + 8 <= len(h):
                w = struct.unpack("<I", h[k:k + 4])[0]
                if w >> 16: out[nm] = (cls, dims, q + k + 4, w >> 16, w & 0xffff)
                else: b = struct.unpack("<I", h[k + 4:k + 8])[0]; out[nm] = (cls, dims, q + k + 8, b, w)
            else: out[nm] = (cls, dims, None, None, None)
            p = q + (n + 7) // 8 * 8 if n % 8 else q + n
    return out
def data(path):
    """samples x channels, float32 memory map (uV)"""
    c, d, o, b, t = fields(path)["data"]; assert t == 7 and b == 4 * d[0] * d[1], (c, d, o, b, t); return np.memmap(path, dtype="<f4", mode="r", offset=o, shape=(d[1], d[0]))
if __name__ == "__main__":
    import sys, scipy.io as sio
    for p in sys.argv[1:]:
        X = data(p); m = sio.loadmat(p, variable_names=["data"])["data"]; print(p.split("/")[-1], X.shape, np.array_equal(np.asarray(X).T, m), {k: v for k, v in fields(p).items() if v and k in ("data", "times", "srate")})
