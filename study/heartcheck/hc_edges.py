"""AFTER reading heart.py. (1) Does heart.rows / heart.maps of the project equal my reading of it? (2) Edges: how often the last value is held, and whether the back-filled start of a scan ever takes a value from after a scored volume.
(3) Cut test on the project's own code: beats after a volume removed, do the inputs of that volume and of all earlier ones stay the same?      python hc_edges.py SET ..."""
import json, sys
sys.path.insert(0, "/data/code/model18")
import numpy as np
import heart, cablea
import hc_core as c
from hc_switch import numbers_code

out = {}
for d in sys.argv[1:]:
    runs = cablea.source(d, ["cf2"]); first, held, late, diff, cut, share = [], [], [], [], [], []
    rng = np.random.default_rng(0); HR = {i: heart.rows(r) for i, r in enumerate(runs)}; VR = [cablea.vols(r) for r in runs]; I = list(range(len(runs))); pop_tr = I; M = heart.maps(HR, I, pop_tr, VR)
    keep = heart.beats
    for i, r in enumerate(runs):
        t, amp = keep(r); x, f0, h = numbers_code(t, len(r["valid"])); diff.append(np.abs(x - HR[i][:, :2]).max()); first.append((f0 + 1) * .8); held.append(h); v0 = c.FIRST * r["tr"]; late.append((f0 + 1) * .8 > v0)
        rr = np.diff(t); share.append(((rr <= .4) | (rr >= 1.8)).mean())
        if i % max(1, len(runs) // 25) == 0:                       # cut test on up to 25 scans of the set, three volumes each
            for v in rng.integers(20, len(r["Ynb"]), 3):
                T = v * r["tr"]; heart.beats = lambda q, T=T, t=t, a=amp: (t[t <= T], a[t <= T]); H2 = dict(HR); H2[i] = heart.rows(r); m = heart.maps(H2, [i], [i], VR); m0 = heart.maps(HR, [i], [i], VR); heart.beats = keep
                # same starting variance for both: take it from the full scan, so only the beats differ
                full, half = [heart.lagged(heart.causal(q[:, :2], HR[i][:, :2].var(0)), np.ones(2), VR[i][1], heart.lag_basis()) for q in (HR[i], H2[i])]; k = VR[i][0] <= v; cut.append(float(np.abs(full[k] - half[k]).max())); 
    out[d] = dict(scans=len(runs), my_reading_minus_code=float(max(diff)), first_value_s=dict(median=float(np.median(first)), latest=float(max(first))), first_value_after_first_scored_volume=int(sum(late)), share_of_grid_points_held=dict(median=float(np.median(held)), highest=float(max(held)), scan=runs[int(np.argmax(held))]["run"]), intervals_left_out=dict(median=float(np.median(share)), highest=float(max(share))), cut_tests=len(cut), largest_change_before_the_cut=float(max(cut)))
    print(d, json.dumps(out[d], indent=1), flush=True)
(c.OUT / f"edges_{'_'.join(sys.argv[1:])}.json").write_text(json.dumps(out, indent=1))
