"""EEG only: is the outside EEG sane, and does the flicker start where the markers say?   python eeg_check.py EEGDIR OUT.json
For every recording outside (out), scanner off (off) and during fMRI (in, the colleague's /data/nat/eeg):
 spec     median power over the 61 channels per Hz, 1 to 70 Hz (median over 4 s windows, average reference)
 line     power at 60 Hz over the power 3 to 8 Hz below it, median and worst channel
 loud     1-45 Hz loudness in uV: median channel, least and most loud channel over the median channel;  over500: share of 0.8 s bins with a sample beyond 500 uV in any channel
 ssvep    power at 12 and 24 Hz over its neighbours, flicker blocks and rest blocks, best of O1 Oz O2 POz PO3 PO4
 onset    when the flicker response passes half of its steady size, s after the marker S 25; offset: when it falls below half, s after S 25 + 20 s; onset_ratio: steady size over its spread in the rest before
          (below about 5 the two times mean little); course: the response from -6 to 26 s, every 0.1 s; base: the measured flicker rate in Hz
 alpha    8-11 Hz log power, flicker minus rest, posterior channels;  a129: the same for 11-13 Hz"""
import json, re, sys, warnings; warnings.filterwarnings("ignore"); sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "lib")]
import runs as N
OCC = ["O1", "Oz", "O2", "POz", "PO3", "PO4"]; POST = ["P3", "P4", "O1", "O2", "P7", "P8", "Pz", "POz", "Oz"]; R = {r["run"]: r for r in N.runs()}
def one(f, kind, person_ses):
    z = np.load(f); x = z["eeg"][:, :51450].astype(float) * 1e6; ch = [str(c) for c in z["channels"]]; oc, po = [ch.index(c) for c in OCC], [ch.index(c) for c in POST]
    if kind == "in":
        L = json.load(open(f"/data/nat/eeg/log/{person_ses}-checker.json")); p0 = L["p0"]; import recs; m = recs.markers(N.path(R[f"{person_ses}-checker"], "eeg")); flick, rest, end = [(np.array(m[k]) - p0) / 5000 for k in ("flick", "rest", "end")]
    else: flick, rest = z["flick"], z["rest"]; end = np.array([2 * flick[-1] - rest[-1]])
    a = x - x.mean(0); fr, P = welch(a, fs=250, nperseg=1000, noverlap=500, average="median"); s = np.array([np.median(P[:, np.abs(fr - k) <= .5].mean(1)) for k in range(1, 71)]); i60 = np.abs(fr - 60) < .3; nb = (fr >= 52) & (fr <= 57); line = P[:, i60].max(1) / P[:, nb].mean(1)
    v = sosfiltfilt(butter(4, [1, 45], "band", fs=250, output="sos"), x, axis=1); sd = v.std(1); big = (np.abs(x[:, :x.shape[1] // 200 * 200]).reshape(len(x), -1, 200).max(2) > 500).any(0).mean()
    t = np.arange(x.shape[1]) / 250; on = np.zeros(len(t), bool); off = np.zeros(len(t), bool)
    for b in flick: on |= (t >= b + 1) & (t < b + 19.5)
    for b in rest: off |= (t >= b + 2) & (t < b + 19.5)
    def blocks(m): k = np.flatnonzero(m); g = np.split(k, np.flatnonzero(np.diff(k) > 1) + 1); return [q for q in g if len(q) >= 2500]
    def spec(m): return np.mean([np.abs(np.fft.rfft((a[:, q[j:j + 1000]] - a[:, q[j:j + 1000]].mean(1, keepdims=True)) * np.hanning(1000), axis=1)) ** 2 for q in blocks(m) for j in range(0, len(q) - 999, 500)], 0)
    Pon, Pof = spec(on), spec(off); f4 = np.arange(501) / 4; rat = lambda P, h: float(max(P[i, h * 4] / P[i, [h * 4 - 6, h * 4 - 5, h * 4 - 4, h * 4 + 4, h * 4 + 5, h * 4 + 6]].mean() for i in oc)); lp = lambda lo, hi: float(np.mean(np.log(Pon[po][:, (f4 >= lo) & (f4 < hi)].mean(1)) - np.log(Pof[po][:, (f4 >= lo) & (f4 < hi)].mean(1))))
    def course():
        """flicker response along its own phase: in every block the 12 and 24 Hz parts of 2 to 18 s give weight and phase of each occipital channel; the part of the EEG with this phase is followed from 6 s before the
        block to 6 s after it (0.5 s window). Rhythms of the brain have no fixed phase and average out. Mean of the blocks, steady part = 1"""
        w = np.hanning(127)[1:-1]; w /= w.sum(); k = np.arange(-1500, 6501); E = []; f0 = np.fft.rfftfreq(2 ** 17, 1 / 250)
        S = sum(np.abs(np.fft.rfft(a[oc][:, int((b + 2) * 250):int((b + 18) * 250)] * np.hanning(int((b + 18) * 250) - int((b + 2) * 250)), 2 ** 17, axis=1)) ** 2 for b in flick).sum(0); near = (f0 > 11.9) & (f0 < 12.1); base = f0[near][S[near].argmax()]
        for b in flick:
            j = int(round(b * 250)) + k; ok = (j >= 0) & (j < x.shape[1]); j = np.clip(j, 0, x.shape[1] - 1); y = 0; s = 0
            for h in (1, 2):
                z = a[oc][:, j] * np.exp(-2j * np.pi * h * base * k / 250); c = z[:, (k >= 500) & (k < 4500)].mean(1); y = y + np.convolve((np.conj(c)[:, None] * z).sum(0).real, w, "same"); s += (np.abs(c) ** 2).sum()
            E.append(np.where(ok, y / s, np.nan))
        return np.nanmean(E, 0), k / 250, float(base)
    e, T, base = course(); up = np.flatnonzero((e >= .5) & (T > -2)); dn = np.flatnonzero((e < .5) & (T > 18)); quiet = float(np.nanstd(e[(T > -5.5) & (T < -.5)])); o, f_ = (round(float(T[up[0]]), 2), round(1 / quiet, 1)), (round(float(T[dn[0]]) - 20, 2) if len(dn) else None,)
    return dict(kind=kind, rec=person_ses, spec=[round(float(q), 4) for q in s], line=[round(float(np.median(line)), 2), round(float(line.max()), 1)], loud=[round(float(np.median(sd)), 2), round(float(sd.min() / np.median(sd)), 2), round(float(sd.max() / np.median(sd)), 2)], over500=round(float(big), 4), ssvep12=[round(rat(Pon, 12), 1), round(rat(Pof, 12), 1)], ssvep24=[round(rat(Pon, 24), 1), round(rat(Pof, 24), 1)], onset=o[0], onset_ratio=o[1], offset=f_[0], base=round(base, 3), course=[round(float(q), 3) for q in e[::25]], alpha=round(lp(8, 11), 3), a1113=round(lp(11, 13.01), 3), theta=round(lp(4, 7), 3), beta=round(lp(15, 23), 3), bad=[str(c) for c in z["bad"]])
if __name__ == "__main__":
    D = Path(sys.argv[1]); o = []
    for f in sorted(D.glob("nat*.npz")):
        if ".part" in f.name: continue
        p, k = f.stem.rsplit("-", 1); o.append(one(f, k, p))
    for f in sorted(Path("/data/nat/eeg").glob("nat*-checker.npz")): o.append(one(f, "in", f.stem.replace("-checker", "")))
    json.dump(o, open(sys.argv[2], "w")); q = lambda v: [round(float(np.quantile([x for x in v if x is not None], p)), 2) for p in (0, .1, .5, .9, 1)]
    for k in ("out", "off", "in"):
        L = [r for r in o if r["kind"] == k]; print(k, len(L), "| spectrum 2 6 10 20 30 40 45 55 60 65 Hz", [round(float(np.median([r["spec"][h - 1] for r in L])), 3) for h in (2, 6, 10, 20, 30, 40, 45, 55, 60, 65)]); [print("   ", n, "0/10/50/90/100%", q([g(r) for r in L])) for n, g in dict(line_median=lambda r: r["line"][0], line_worst=lambda r: r["line"][1], loud=lambda r: r["loud"][0], least=lambda r: r["loud"][1], most=lambda r: r["loud"][2], over500=lambda r: r["over500"], ssvep12_on=lambda r: r["ssvep12"][0], ssvep12_rest=lambda r: r["ssvep12"][1], ssvep24_on=lambda r: r["ssvep24"][0], onset=lambda r: r["onset"], onset_ratio=lambda r: r["onset_ratio"], offset=lambda r: r["offset"], alpha=lambda r: r["alpha"], a1113=lambda r: r["a1113"], theta=lambda r: r["theta"], beta=lambda r: r["beta"], n_bad=lambda r: len(r["bad"]), base=lambda r: r["base"]).items()]; c = np.nanmean([r["course"] for r in L], 0); T = np.arange(len(c)) * .1 - 6; print("    mean course of the group: passes half", round(float(T[np.flatnonzero((c >= .5) & (T > -2))[0]]), 2), "s after S 25, falls below half", round(float(T[np.flatnonzero((c < .5) & (T > 18))[0]]) - 20, 2), "s after the end marker")
