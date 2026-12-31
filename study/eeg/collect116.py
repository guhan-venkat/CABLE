"""All results in one file, one line each.   python collect116.py OUT.jsonl"""
import sys, json, glob, numpy as np
W = dict(own="common recipe", loops="common recipe and loops", none="no heartbeat step", perfect="the known EEG itself, passed through the authors' filters", reg="registered cleaning", regbeats="registered step on the true beats, right matrix", table="common recipe with the beats of the audit's table", obs3="same chain, heartbeat step of FMRIB (optimal basis sets, mean + 3)", ica="same chain, heartbeat step ICA (MNE)", ssp1="same chain, heartbeat step signal space projection, 1 component", ssp2="same chain, heartbeat step signal space projection, 2 components", ssp3="same chain, heartbeat step signal space projection, 3 components",
    pairs="common recipe on pairs, electrodes at the end", raw="common recipe from the raw file", rawpairs="common recipe on pairs from the raw file", ratio2="components 2 times stronger in beats", ratio4="components 4 times stronger in beats", mean="mean beat only", rounds1="1 round", rounds2="2 rounds", notemplate="no volume template", notch="notches in place of the template", nopump="no pump step", fixedpump="pump at a constant rate", judgelast="bad electrodes judged only at the end", noends="ends of the run not treated")
lab = lambda v: W.get(v) or ("loops before the heartbeat step %s, after it %s (delays _ window in s, 0 = whole run)" % tuple("not used" if q == "-" else q for q in v.split("/")) if "/" in v else v)
f = open(sys.argv[1], "w"); n = {}; put = lambda d: (f.write(json.dumps(d) + "\n"), n.__setitem__(d["kind"], n.get(d["kind"], 0) + 1)); L = "/data/eeg116/log/"; r3 = lambda v: round(v, 3)
info = lambda s, k: json.loads(str(np.load(f"/data/eeg116/syn/{s}/{k}.npz")["info"])); lines = lambda p: [json.loads(l[5:] if l.startswith("JSON ") else l) for l in open(p) if l[:5] == "JSON " or l[:1] == "{"]
def row(s, kind, q, version, **k): i = info(s, q["name"]); put(dict(kind=kind, name=q["name"], source=i["src"], eeg_of=i["lemon"], state=i["kind"], version=version, **k, corr_median_worst_error={b: [r3(q["r"][b]), *([r3(q["low"][b])] if "low" in q else [None]), r3(q["err"][b])] for b in q["r"]}, mean=r3(q["mean"]), worst=r3(q["worst"])))
FIN, BEF = "common recipe and loops", " (program before the beats at the ends were decided again)"
for st, kind in (("held", "synthetic, held out"), ("dev", "synthetic, development")):                                    # the final program
    for p in sorted(glob.glob(f"{L}try/{st}_*_f.log")):
        for q in lines(p): row(st, kind, q, {"own": "common recipe", "loops": FIN}[q["v"]])
seen = set()                                                                                                             # rivals and choices
for st, kind, logs in (("held", "synthetic, held out", ("a",)), ("dev", "synthetic, development", ("a", "b", "L", "M"))):
    for t in logs:
        for p in sorted(glob.glob(f"{L}try/{st}_*_{t}.log")):
            for q in lines(p):
                if (q["name"], q["v"]) in seen: continue
                seen.add((q["name"], q["v"])); v = q["v"]; row(st, kind, q, lab(v) + ("" if v in ("none", "perfect", "reg", "regbeats") or v[:3] in ("obs", "ica", "ssp") else BEF))
for q in lines(L + "guard_held.jsonl"):
    if q["error"]: row("held", "synthetic, held out", q, FIN + BEF, gain_error=q["error"])
for p in ("guard_dev1", "guard_dev2", "guard_dev3"):
    for q in lines(L + p + ".jsonl"): row("dev", "synthetic, development", q, "common recipe and loops, guard %.0f%%" % (100 * q["guard"]) + BEF, gain_error=q["error"])
for q in lines("/data/eeg116/after_final.jsonl"): put(dict(kind="run, before and after", **q))
for q in lines("/data/eeg116/erp_final.jsonl"): put(dict(kind="run, answer to the stimuli", **q))
for p, v in (("addknown", "no guard"), ("addknown_guard", "guard 40%")):
    for q in lines(f"/data/eeg116/{p}.jsonl"): put(dict(kind="run with known EEG added: size recovered and correlation", guard=v, **q))
for d, kind in (("oddball", "log, common recipe"), ("oddball_loops", "log, common recipe and loops")):
    for p in sorted(glob.glob(f"/data/eeg2/{d}/log/*.json")): q = json.load(open(p)); [q.pop(k, None) for k in ("loudness", "to_pred", "corr_pred", "unlike")]; put(dict(kind=kind, **q))
f.close(); print(n)
