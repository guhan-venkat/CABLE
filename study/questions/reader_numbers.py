"""Numbers that readers of the first draft asked for and that the stored results already hold.   python reader_numbers.py RESULTS_FOLDER OUT.json"""
import itertools, json, sys; from pathlib import Path
import numpy as np
from scipy.stats import t as tdist
rng = np.random.default_rng(0); R = Path(sys.argv[1]); L = lambda f: json.loads((R / f).read_text()); out = {}
def ci(d):
    d = np.asarray(d, float); h = tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); s = np.concatenate([np.abs((rng.choice([-1., 1.], (10000, len(d))) * d).mean(1)) for _ in range(10)]); return dict(mean=round(float(d.mean()), 4), low=round(float(d.mean() - h), 4), high=round(float(d.mean() + h), 4), up=int((d > 0).sum()), n=len(d), p=round(float((1 + (s >= abs(d.mean()) - 1e-12).sum()) / 100001), 5))
exact = lambda d: float(np.mean([abs(np.mean(np.array(s) * d)) >= abs(np.mean(d)) - 1e-12 for s in itertools.product((1, -1), repeat=len(d))]))
def say(k, v): out[k] = v; print(f"{k}: {v}")
# people curve
P = L("people_curve.json"); r = {k: np.array(v) for k, v in P["r"].items()}
for n in ("8", "16", "32", "64", "0"): say(f"curve, {P['sizes'][n]:.0f} people: linear {r[n + '/est'].mean():.4f}, one layer {r[n + '/mlp'].mean():.4f}, one layer minus linear", ci(r[n + "/mlp"] - r[n + "/est"]))
for m in ("est", "mlp"): say(f"curve, {m}: from 32 to all people", ci(r["0/" + m] - r["32/" + m])); say(f"curve, {m}: from 64 to all people", ci(r["0/" + m] - r["64/" + m]))
say("curve: gain of the network minus gain of the linear model, 32 to all", ci(r["0/mlp"] - r["32/mlp"] - r["0/est"] + r["32/est"])); say("curve: gain of the network minus gain of the linear model, 8 to all", ci(r["0/mlp"] - r["8/mlp"] - r["0/est"] + r["8/est"]))
q = {k: np.array(v) for k, v in L("lodo_people.json")["r"].items()}; print([k for k in q]); say("left-out sets, 119 people: one layer minus linear", ci(q["lodo/maps_mlp"] - q["lodo/maps_est"]))
# new site against own site in ds000116
a, b = L("newsites_k2b.json"), L("new_people_ds000116.json"); x, y = np.array(a["r"]["CABLE"]).mean(1), np.array(b["r"]["cable"]).mean(1); assert [u.split(":")[1] for u in a["people"]] == b["people"]; say(f"ds000116: trained elsewhere on 54 people {x.mean():.4f} minus trained on the site's own people {y.mean():.4f}", ci(x - y))
# what is kept without the global signal (same six regions) and without the heart (seven signals)
for s, g, h in (("neurobolt", "noglobal/noglobal_neurobolt.json", "noheart_neurobolt.json"), ("ds003768", "noglobal/noglobal_ds003768.json", "noheart_ds003768.json"), ("ds000116", "noglobal_ds000116.json", "noheart_ds000116.json"), ("natview", "noglobal_natview.json", "noheart_natview.json")):
    f, g, h = L(f"new_people_{s}.json"), L(g), L(h); H = h.get("r", h); print(s, "| six regions: with the global signal, without it, share kept || seven signals: with the heart, without, share kept")
    for m in g["r"]:
        six, ng = np.array(f["r"][m])[:, :6].mean(1), np.array(g["r"][m]).mean(1); se, nh = np.array(f["r"][m]).mean(1), np.array(H[m]).mean(1) if m in H else None; out[f"{s} {m} kept"] = dict(six=float(six.mean()), noglobal=float(ng.mean()), share_global=float(ng.mean() / six.mean()), seven=float(se.mean()), noheart=None if nh is None else float(nh.mean()), share_heart=None if nh is None else float(nh.mean() / se.mean())); print(f"   {m:10s} {six.mean():.3f} {ng.mean():.3f} {ng.mean() / six.mean():.0%} || {se.mean():.3f} " + ("" if nh is None else f"{nh.mean():.3f} {nh.mean() / se.mean():.0%}"))
# released split: five people
b = L("benchmark.json"); who = [s.split("-scan")[0] for s in b["scans"]]; U = sorted(set(who)); c = {m: np.array([np.mean([np.mean(v) for v, w in zip(b["r"][m], who) if w == u]) for u in U]) for m in b["r"]}; say("released split, people", U); say("released split, CABLE minus our UnEBOLT per person", np.round(c["cable"] - c["unebolt"], 3).tolist()); say("released split, mean over scans", {m: round(float(np.mean(v)), 4) for m, v in b["r"].items()}); say("released split, CABLE by scan", np.round(np.mean(b["r"]["cable"], 1), 3).tolist()); say("released split, CABLE minus UnEBOLT over five people", ci(c["cable"] - c["unebolt"]))
# sites
s = L("sites_people.json"); site = np.array([u.split(":")[0] for u in s["people"]]); d = np.array(s["r"]["5"]) - np.array(s["r"]["1"]); e = np.array(s["r"]["3"]) - np.array(s["r"]["1"]); V = list(dict.fromkeys(site)); say("five sites minus one, by left-out site", {v: round(float(d[site == v].mean()), 4) for v in V}); say("exact two-sided p over six sites", exact(np.array([d[site == v].mean() for v in V]))); say("three sites minus one, by left-out site", {v: round(float(e[site == v].mean()), 4) for v in V})
json.dump(out, open(sys.argv[2], "w"), indent=0)
