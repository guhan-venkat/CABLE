import json, numpy as np
O = json.load(open("/data/rev/out/belt.json")); G = {r: json.load(open(f"/data/nat/eeg/log/{r}.json"))["from_"] for r in O}
for t in (.3, .4, .5): S = [r for r in O if (O[r].get("peak") or 0) > t]; l = np.array([O[r]["lag"] for r in S]); print(f"peak above {t}: {len(S)} runs, lag median {np.median(l):+.2f} s, range {l.min():+.1f} to {l.max():+.1f}, beyond 1.5 s: {[(r, round(O[r]['lag'], 1), round(O[r]['peak'], 2), round(O[r]['at0'], 2), G[r]) for r in S if abs(O[r]['lag']) > 1.5]}, people {len({r.split('-')[0] for r in S})}, from gradients {sum(G[r] == 'gradients' for r in S)}")
U = json.load(open("/data/code2/jne/twoday/runs_used.json"))
for k in (0, 1): S = [r for r in O if r.split("-scan")[0] in U["days"] and int(r.split("-scan")[1][0]) == U["days"][r.split("-scan")[0]][k] and O[r].get("cc")]; c = np.mean([O[r]["cc"] for r in S], 0); print("day", k + 1, len(S), "runs, mean envelope -3..3 s", np.round(c[9:16], 3).tolist())
