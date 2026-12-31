import numpy as np, sys, os
def show(f, full=False):
    try: z = np.load(f, allow_pickle=False)
    except Exception as e: print(f, "ERR", e); return
    if isinstance(z, np.ndarray): print(f, z.shape, z.dtype); return
    print(f)
    for k in z.files:
        try: a = z[k]
        except Exception as e: print("   ", k, "ERR", str(e)[:60]); continue
        s = f"    {k}: {a.shape} {a.dtype}"
        if a.size and a.size <= 6: s += f" = {a}"
        elif a.ndim == 1 and a.dtype.kind in "fiu": s += f" first {a[:3]} last {a[-2:]}"
        print(s)
for f in sys.argv[1:]: show(f)
