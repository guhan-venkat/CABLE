"""Share of the resting runs of ds003768 that was scored as sleep (stages from the authors' files, one row per 30 s).
    python asleep.py OUT.json"""
import json, re, sys, numpy as np
runs = json.load(open("/data/folds2/c3_folds.json"))["runs"]; P = {}
for n in runs:
    s, k = re.match(r"sub(\d+)-scan0?(\d+)", n).groups(); rows = [l.split("\t")[-3:] for l in open(f"/sleep/stages/sub-{int(s):02d}-sleep-stage.tsv").read().replace("\r", "").strip().split("\n")[1:]]      # one file has an extra first column
    P[n] = [r[2].strip() for r in rows if r[0].strip() == f"task-rest_run-{k}"]; assert P[n], n
E = [x for e in P.values() for x in e]; asleep = lambda x: x[0] in "123NR"; scored = [x for x in E if x[0] in "W123NR"]; U = {}
for n, e in P.items(): U.setdefault(n[:5], []).extend(e)
f = [float(np.mean([asleep(x) for x in e if x[0] in "W123NR"])) for e in U.values()]
o = dict(runs=len(runs), people=len(U), epochs=len(E), scored=len(scored), asleep=sum(map(asleep, scored)), share=round(sum(map(asleep, scored)) / len(scored), 4), mean_over_people=round(float(np.mean(f)), 4), median_over_people=round(float(np.median(f)), 4), never_asleep=sum(x == 0 for x in f), labels={k: E.count(k) for k in sorted(set(E))})
print(o); json.dump(o, open(sys.argv[1], "w"))
