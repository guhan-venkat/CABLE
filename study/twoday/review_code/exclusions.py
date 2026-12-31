"""Exclusions rebuilt from the raw measures, own code. FD from the six motion courses (AFNI: roll pitch yaw in degrees, dS dL dP in mm), Power 2012, 50 mm."""
import json, numpy as np, os, re, csv, datetime, collections
inv = json.load(open("/data/list/inventory.json")); U = json.load(open("/data/code2/jne/twoday/runs_used.json")); D = "/data/nat"
rows = {}; stated = {r["run"]: r for r in csv.DictReader(open("/data/code2/jne/twoday/runs.csv"))}
for r in inv:
    s, d, t = r["sub"][4:], int(r["ses"][4:]), re.sub(r"_run-0?(\d+)", r"-\1", r["task"]); n = f"nat{s}-scan{d}-{t}"; why = []
    if t == "peer": rows[n] = dict(why=["peer"], start=r["segs"][0] if r.get("segs") else None); continue
    e, f, c = (os.path.exists(p) for p in (f"{D}/eeg/{n}.npz", f"{D}/fmri/{n}.npz", f"{D}/cache3/{n}.npz"))
    if not e: rows[n] = dict(why=["no EEG"], start=None, triggers="n_trig" in r); continue
    if not f or not c: rows[n] = dict(why=["no fMRI/feat"], start=None); continue
    z = np.load(f"{D}/fmri/{n}.npz"); m = z["motion"]; q = np.abs(np.diff(m, axis=0)); fd = np.r_[0, q[:, 3:].sum(1) + 50 * np.deg2rad(q[:, :3]).sum(1)]; assert np.allclose(fd, z["fd"], atol=1e-6), n
    k = np.load(f"{D}/cache3/{n}.npz"); ok = np.isfinite(k["v26_cf2"]).all(1).mean(); vols = len(k["Ynb"])
    if fd.max() > 3 or fd.mean() > .5: why.append("motion")
    if ok < .5: why.append("EEG")
    if float(z["dice"]) < .85: why.append("dice")
    rows[n] = dict(why=why, maxfd=float(fd.max()), meanfd=float(fd.mean()), eeg=float(ok), dice=float(z["dice"]), vols=vols, start=r["segs"][0], bold=r["dim"][3])
keep = sorted(n for n, v in rows.items() if not v["why"]); print("runs", len(rows), "kept by me", len(keep), "kept by them", len(U["runs"]), "identical list", keep == sorted(U["runs"]))
print(collections.Counter(tuple(v["why"]) for v in rows.values()))
print("only mine", set(keep) - set(U["runs"]), "only theirs", set(U["runs"]) - set(keep))
# near misses: how close to the limits are runs on either side?
v = sorted(((x["maxfd"], n) for n, x in rows.items() if "maxfd" in x and 2.4 < x["maxfd"] < 3.6)); print("max FD near 3 mm:", [(n, round(a, 2)) for a, n in v])
v = sorted(((x["meanfd"], n) for n, x in rows.items() if "meanfd" in x and .4 < x["meanfd"] < .6)); print("mean FD near .5 mm:", [(n, round(a, 3)) for a, n in v])
print("lowest EEG share", sorted((round(x["eeg"], 3), n) for n, x in rows.items() if "eeg" in x)[:6], "lowest dice", sorted((round(x["dice"], 3), n) for n, x in rows.items() if "dice" in x)[:4])
# days
P = lambda s: datetime.datetime.strptime(s[:14], "%Y%m%d%H%M%S"); st = collections.defaultdict(list)
for n, x in rows.items():
    if x.get("start"): st[n.split("-scan")[0], int(n.split("-scan")[1][0])].append(P(x["start"]))
for p in sorted({n.split("-scan")[0] for n in keep}):
    S = [2, 3] if p == "nat17" else [1, 2]; L = [[n for n in keep if n.startswith(f"{p}-scan{s}-")] for s in S]; m = [sum(rows[n]["vols"] - 12 for n in l) * 2.1 / 60 for l in L]
    t = min(map(len, L)) >= 3 and min(m) >= 10
    if t != (p in U["days"]): print("DIFFERENT", p)
    if t: gap = (min(st[p, S[1]]).date() - min(st[p, S[0]]).date()).days; assert gap == U["days_between"][p], p; print(p, S, "runs", list(map(len, L)), "minutes", [round(x, 1) for x in m], "days", gap, "same clock day?", min(st[p, S[1]]).date() == min(st[p, S[0]]).date())
    elif all(L): print(p, "not tested", list(map(len, L)), [round(x, 1) for x in m])
print("stated table agrees:", all((stated[n]["why"] == "") == (not rows[n]["why"]) for n in stated))
# motion exclusions by person and day
c = collections.Counter(n[:11] for n, x in rows.items() if "motion" in x["why"]); print("runs out for motion", dict(sorted(c.items())))
json.dump(rows, open("/data/rev/out/exclusions.json", "w"), default=str)
