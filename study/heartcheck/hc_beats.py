"""My own beat finder. Band-pass, template of the beat from a first pass, matched filter, then the most likely chain of beats (dynamic programming over candidate peaks, with a price for intervals far from the local rhythm).
    python hc_beats.py nb|rest|ucl OUTDIR      compares with the saved beat times"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, fftconvolve, find_peaks, sosfiltfilt
import hc_core as c


def template(b, pk, fs, post=0.25):
    a, z = int(0.15 * fs), int(post * fs)
    pk = pk[(pk > a) & (pk < len(b) - z)]
    return np.median(np.stack([b[p - a:p + z] for p in pk]), 0), a


def matched(b, tpl):
    """correlation of the template with the signal at every shift, and the size of the beat there (1 = typical)"""
    q = tpl - tpl.mean()
    k = q[::-1] / np.sqrt((q * q).sum())
    num = fftconvolve(b, k, "valid")
    n = len(tpl)
    cs, cq = np.r_[0, np.cumsum(b)], np.r_[0, np.cumsum(b * b)]
    e = (cq[n:] - cq[:-n]) - (cs[n:] - cs[:-n]) ** 2 / n
    return num / np.sqrt(np.maximum(e, 1e-12 * np.median(np.abs(e)) + 1e-30)), num / np.sqrt((q * q).sum())


def align(b, pk, fs, post, dist):
    """three rounds of template and matched filter"""
    for _ in range(3):
        tpl, a = template(b, pk, fs, post)
        cc, size = matched(b, tpl)
        s = cc * np.clip(size, 0, 1)
        q, _ = find_peaks(s, height=0.5, distance=int(dist * fs))
        if len(q) > 20: pk = q + a
    return pk, s, tpl, a


def chain(s, q, fs, d0):
    """the most likely series of beats through the peaks of the matched filter"""
    cand, _ = find_peaks(s, height=0.15, distance=int(0.06 * fs))
    t, v = cand / fs, s[cand]
    strong = q / fs
    d, mid = np.diff(strong), strong[1:]
    d = np.where((d > 0.6 * d0) & (d < 1.5 * d0), d, np.nan)
    near = [d[np.abs(mid - u) < 15] for u in t]
    loc = np.array([np.nanmedian(x) if np.isfinite(x).sum() > 4 else d0 for x in near])
    V, back = v - 0.3, np.full(len(t), -1)
    best, besti, j0 = -1.0, -1, 0                # best chain that ended long ago (a hole in the ECG)
    for j in range(len(t)):
        opt, arg, i = 0.0, -1, j - 1
        while i >= 0 and t[j] - t[i] < 2.3:
            gap = t[j] - t[i]
            if gap > 0.33:
                w = V[i] - 6 * np.log(gap / loc[j]) ** 2
                if w > opt: opt, arg = w, i
            i -= 1
        while j0 < len(t) and t[j0] < t[j] - 2.3:
            if V[j0] > best: best, besti = V[j0], j0
            j0 += 1
        if best - 2.5 > opt: opt, arg = best - 2.5, besti
        V[j] += opt; back[j] = arg
    j, out = int(np.argmax(V)), []
    while j >= 0: out.append(j); j = back[j]
    return cand[np.array(out[::-1])]


def find(ecg, fs):
    x = np.nan_to_num(np.asarray(ecg, np.float64))
    x = x / (np.median(np.abs(x - np.median(x))) + 1e-30)
    b = sosfiltfilt(butter(3, [5, 30], "band", fs=fs, output="sos"), x - np.median(x))
    e = np.sqrt(uniform_filter1d(b * b, int(0.08 * fs)))
    top = uniform_filter1d(maximum_filter1d(np.minimum(e, 4 * np.median(maximum_filter1d(e, int(2 * fs)))), int(1.6 * fs)), int(10 * fs))
    pk, _ = find_peaks(e / top, height=0.45, distance=int(0.42 * fs))
    pk, s, tpl, a = align(b, pk, fs, 0.25, 0.42)
    d = np.diff(pk) / fs
    P = float(np.median(d[(d > 0.4) & (d < 1.6)]))
    k = chain(s, pk - a, fs, P); note = round(P, 3)
    if 2 * P < 1.7:                              # is every second one noise or a T wave? try half the rate and look at what stands in the middle between two beats
        pk2, s2, tpl2, a2 = align(b, pk[::2], fs, 0.25, 1.2 * P)
        k2 = chain(s2, pk2 - a2, fs, 2 * P)
        d2 = np.diff(k2) / fs
        mid = [s2[i + int(0.35 * (j - i)):i + int(0.65 * (j - i))].max() for i, j in zip(k2[:-1], k2[1:]) if 0.4 < (j - i) / fs < 1.8]
        if d2[(d2 > 0.4) & (d2 < 1.8)].sum() > 0.85 * len(b) / fs and np.median(mid) < 0.9 * np.median(s2[k2]):
            k, s, tpl, a, note = k2, s2, tpl2, a2, round(2 * P, 3)
    r0 = int(np.argmax(np.abs(tpl[:a + int(0.12 * fs)]))) - a                 # place of the largest deflection in the template
    y0, y1, y2 = s[np.maximum(k - 1, 0)], s[k], s[np.minimum(k + 1, len(s) - 1)]
    den = y0 - 2 * y1 + y2
    sub = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1), 0)
    return (k + a + r0 + np.clip(sub, -0.5, 0.5)) / fs, float(np.median(s[k])), note


def nb_ecg(run):
    m = loadmat(f"/data/evidence/neurobolt_data/EEG/{run}_eeg.set", struct_as_record=False, squeeze_me=True)
    lab = [str(x.labels) for x in m["chanlocs"]]
    y = np.fromfile(f"/data/evidence/neurobolt_data/EEG/{run}_eeg.fdt", np.float32).reshape(-1, int(m["nbchan"]))[:, lab.index("ECG")]
    ev = {}
    for x in np.atleast_1d(m["event"]): ev.setdefault(str(x.type), []).append((float(x.latency) - 1) / float(m["srate"]))
    return y, float(m["srate"]), np.array(ev.get("R", []))


def match(a, b, tol=0.05):
    """share of b found in a, share of a that is in b, after taking out the median shift; median shift a - b"""
    i = np.clip(np.searchsorted(a, b), 1, len(a) - 1)
    near = np.where(np.abs(a[i] - b) < np.abs(a[i - 1] - b), a[i], a[i - 1]) - b
    sh = np.median(near[np.abs(near) < 0.35]) if (np.abs(near) < 0.35).any() else np.nan
    hit = np.abs(near - sh) < tol
    j = np.clip(np.searchsorted(b, a - sh), 1, len(b) - 1)
    back = np.minimum(np.abs(b[j] - (a - sh)), np.abs(b[j - 1] - (a - sh))) < tol
    return hit.mean(), back.mean(), sh, np.std((near - sh)[hit])


if __name__ == "__main__":
    d, out = sys.argv[1], Path(sys.argv[2]) / sys.argv[1]
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for s in c.scans(d):
        r = s["run"]
        saved = np.load(c.EV / f"heart/{d}/{r}.npz")["t"]
        if d == "nb":
            y, fs, mark = nb_ecg(r)
        else:
            f = {"rest": "/data/eeg2b/rest/sub-{}_run-{}.npz", "ucl": str(c.EV / "ucl/eeg/sub-{}_run-{}.npz")}[d].format(r[3:5], int(r[-2:]))
            z = np.load(f); y, fs, mark = z["ecg"], float(z["sfreq"]), z["rpeaks"]
        t, q, note = find(y, fs)
        np.savez(out / f"{r}.npz", t=t)
        inside = saved[(saved > 0) & (saved < len(y) / fs)]
        got, right, sh, sd = match(t, inside)
        same = len(mark) == len(saved) and np.allclose(mark, saved, atol=1e-6)
        rep[r] = dict(mine=len(t), saved=len(saved), saved_in_ecg=len(inside), found=round(float(got), 4), right=round(float(right), 4), shift_ms=round(1000 * float(sh), 1), jitter_ms=round(1000 * float(sd), 1), quality=round(q, 3), usual_interval=note, file_marks=len(mark), saved_equals_file_marks=bool(same))
        if d == "nb" and len(mark) > 100:
            g2, r2, s2, _ = match(mark, inside); g3, r3, s3, _ = match(t, mark[(mark > 0) & (mark < len(y) / fs)])
            rep[r].update(marks_vs_saved=[round(float(g2), 4), round(float(r2), 4), round(1000 * float(s2), 1)], mine_vs_marks=[round(float(g3), 4), round(float(r3), 4), round(1000 * float(s3), 1)])
        print(r, rep[r], flush=True)
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    v = np.array([[x["found"], x["right"]] for x in rep.values()])
    print(d, len(rep), "scans: found median %.4f lowest %.4f; right median %.4f lowest %.4f; saved = marks in the file: %d" % (np.median(v[:, 0]), v[:, 0].min(), np.median(v[:, 1]), v[:, 1].min(), sum(x["saved_equals_file_marks"] for x in rep.values())))
