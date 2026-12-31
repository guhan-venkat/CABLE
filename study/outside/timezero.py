"""After the lock, EEG only, no fMRI. Time zero recording by recording.   python timezero.py eeg_check.json OUT.json
eeg_check.py gives for every recording the size of the flicker response from 6 s before to 26 s after the marker S 25 (mean of the five blocks, step 0.1 s). Its field `onset` is the first time this course passes half of its
steady size, searched from -2 s on. That is only good when the response is much larger than the noise: in the median recording inside the scanner the ratio is 2, so noise passes half first and the field shows times before the marker.
Here a block of 20 s is moved along the whole course (start -5 to +5 s) and the start with the highest correlation is taken, which uses all 32 s and not one crossing.
A recording counts as clear when this correlation is .7 or more (chosen by hand). The others are too weak to be timed: there time zero rests on the markers alone."""
import json, sys; sys.dont_write_bytecode = True
import numpy as np
E = json.load(open(sys.argv[1])); T = np.arange(321) * .1 - 6; tau = np.round(np.arange(-5, 5.01, .1), 1); W = np.hanning(7)[1:-1]; W /= W.sum(); B = np.array([np.convolve(((T >= s) & (T < s + 20)).astype(float), W, "same") for s in tau]); o = {}
def best(c):
    ok = np.isfinite(c); r = np.array([np.corrcoef(b[ok], c[ok])[0, 1] for b in B]); return float(tau[r.argmax()]), float(r.max())
for k, name in (("out", "outside"), ("off", "scanner off"), ("in", "during fMRI")):
    L = [r for r in E if r["kind"] == k]; C = np.array([[np.nan if v is None else v for v in r["course"]] for r in L], float); q = [best(c) for c in C]; t, r = np.array(q).T; clear = r >= .7; g = best(np.nanmean(C, 0)); med = best(np.nanmedian(C, 0))
    o[name] = dict(recordings=len(L), clear=int(clear.sum()), start_clear_median=float(np.median(t[clear])), start_clear_quartiles=[float(v) for v in np.quantile(t[clear], [.25, .75])], start_clear_range=[float(t[clear].min()), float(t[clear].max())], within_1s_of_marker_clear=int((np.abs(t[clear] - .5) <= 1).sum()), start_all_median=float(np.median(t)),
        start_mean_course=g[0], r_mean_course=round(g[1], 3), start_median_course=med[0], r_median_course=round(med[1], 3), ratio_median=float(np.median([x["onset_ratio"] for x in L])), field_onset_median=float(np.median([x["onset"] for x in L])), field_onset_median_where_ratio_above_4=float(np.median([x["onset"] for x in L if x["onset_ratio"] > 4])) if any(x["onset_ratio"] > 4 for x in L) else None, n_ratio_above_4=int(sum(x["onset_ratio"] > 4 for x in L)),
        recordings_list={x["rec"]: [round(a, 1), round(b, 2)] for x, a, b in zip(L, t, r)})
    print(name, {a: b for a, b in o[name].items() if a != "recordings_list"}); print("   clear recordings that start more than 1 s away from 0.5 s:", [(x["rec"], round(a, 1), round(b, 2)) for x, a, b in zip(L, t, r) if b >= .7 and abs(a - .5) > 1])
P = {n: {k: v for k, v in o[n]["recordings_list"].items() if v[1] >= .7} for n in o}
for a, b in (("outside", "during fMRI"), ("outside", "scanner off"), ("scanner off", "during fMRI")):
    c = sorted(set(P[a]) & set(P[b])); d = np.array([P[a][k][0] - P[b][k][0] for k in c]); o[f"{a} minus {b}, same person and day"] = dict(n=len(c), median=float(np.median(d)), mean=float(d.mean()), largest=float(np.abs(d).max())); print(a, "minus", b, "same person and day, both clear:", o[f"{a} minus {b}, same person and day"])
json.dump(o, open(sys.argv[2], "w"), indent=1)
