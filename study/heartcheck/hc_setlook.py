import sys, numpy as np, scipy.io as sio
f = sys.argv[1]
try:
    m = sio.loadmat(f, struct_as_record=False, squeeze_me=True)
    e = m["EEG"] if "EEG" in m else None
    print([k for k in m if k[0] != "_"][:60])
    if e is None:
        class E: pass
        e = E(); [setattr(e, k, m[k]) for k in m if k[0] != "_"]
    print("srate", e.srate, "nbchan", e.nbchan, "pnts", e.pnts, "xmin", getattr(e, "xmin", None), "data", str(e.data)[:60] if not isinstance(e.data, np.ndarray) else e.data.shape)
    print([c.labels for c in np.atleast_1d(e.chanlocs)])
    ev = np.atleast_1d(e.event); print(len(ev), [(x.type, x.latency) for x in ev[:6]], [(x.type, x.latency) for x in ev[-3:]])
    print(sorted({str(x.type) for x in ev})[:20])
except NotImplementedError as x: print("v7.3 file", x)
