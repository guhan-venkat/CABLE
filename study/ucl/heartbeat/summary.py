"""Summary of heart.jsonl: median over the 16 people and, in brackets, the worst person.   python summary.py [heart.jsonl]"""
import json, os, sys, numpy as np
D = {}; [D.__setitem__(d["id"], d) for d in map(json.loads, open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "heart.jsonl")))]; D = [D[k] for k in sorted(D)]; print(len(D), "people")
f = lambda v, lo=True: f"{np.median(v):.3f} ({np.min(v) if lo else np.max(v):.3f})"
for src in ("known", "twin", "real"):
    for st in (("AAS", "OBS") if src != "real" else ("no step", "AAS", "OBS")):
        print(f"\n{src:6s} {st}:   kept (lowest) | error/true (highest) | r of signal (lowest) | r of 2 s power course (lowest)")
        for b in ("delta", "theta", "alpha", "beta"): v = np.array([d[src][st][b] for d in D]); print(f"   {b:6s} {f(v[:, 0])} | {f(v[:, 1], False)} | {f(v[:, 2])} | {f(v[:, 3])}")
        if src != "real":
            print("   model's feature, r true-cleaned (lowest):", {k: f([d[src][st]["feature"][k] for d in D]) for k in ("theta", "alpha", "alertness", "all_bins")}); print("   jump at window edges, uV: median", f([d[src][st]["steps"]["jump_median"] for d in D], False), "95 %", f([d[src][st]["steps"]["jump_95"] for d in D], False), "| elsewhere", f([d[src][st]["steps"]["elsewhere"] for d in D], False), "| EEG's own change per sample", f([d[src][st]["steps"]["own_change"] for d in D], False), "| error in volumes 1, 2, 299, 300 against the middle:", np.median([d[src][st]["ends"] for d in D], 0).round(2).tolist(), "max", np.max([d[src][st]["ends"] for d in D], 0).round(2).tolist())
print("\nbeats before / after the scan in the authors' file:", {d["id"]: (d["beats_before_scan"], d["beats_after_scan"]) for d in D}); print("shortest, median, longest interval between marks, s:", {d["id"]: d["interval_s"] for d in D})
print("per person, real AAS theta r, alpha r:", {d["id"]: (d["real"]["AAS"]["theta"][2], d["real"]["AAS"]["alpha"][2]) for d in D}); print("per person, real no-step theta r:", {d["id"]: d["real"]["no step"]["theta"][2] for d in D}); print("per person, real OBS theta r:", {d["id"]: d["real"]["OBS"]["theta"][2] for d in D})
