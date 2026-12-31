"""Order of recording of the used runs per person and day; what the first 5, 10, 20 minutes of the locked arms hold."""
import json, re, collections
from engine import *
start = {}
for r in json.load(open("/data/list/inventory.json")):
    if r.get("segs"): start[f"nat{r['sub'][4:]}-scan{int(r['ses'][4:])}-" + re.sub(r"_run-0?(\d+)", r"-\1", r["task"])] = r["segs"][0]
C = collections.Counter(); share = {5: collections.Counter(), 10: collections.Counter(), 20: collections.Counter()}
for q in TESTED:
    for d in (0, 1):
        L = sorted(day_of(q, d), key=lambda r: start[r]); print(q, "day", d + 1, [task(r) for r in L]); C[tuple(task(r) for r in L[:2])] += 1
        for m in share:
            left = int(round(m * 60 / 2.1))
            for r in L:
                if left >= 10: n = min(left, len(Y0[r])); left -= n; share[m][task(r) if task(r) in ("rest", "checker", "inscapes") else "film"] += n
print(C.most_common(6)); print({m: {k: round(v / sum(c.values()), 2) for k, v in c.items()} for m, c in share.items()})
