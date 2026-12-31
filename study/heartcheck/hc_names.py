import sys, numpy as np, collections, os
for f in sys.argv[1:]:
    if not os.path.exists(f): print(f, "missing"); continue
    z = np.load(f, allow_pickle=False); c = collections.OrderedDict()
    for k in z.files: p = k.split("|"); c.setdefault("|".join(p[:-1]) if len(p) > 1 else k, []).append(p[-1])
    print(f, len(z.files), "keys")
    for k, v in list(c.items())[:40]:
        kk = k + "|" + v[0] if k + "|" + v[0] in z.files else k; print("   ", repr(k), len(v), v[:2], z[kk].shape, z[kk].dtype)
