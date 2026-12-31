"""One JSON with every number of the refutation: OUT/refute.json"""
import sys, os, json; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from base import OUT, tint
J = lambda n: json.loads((OUT / n).read_text()) if (OUT / n).exists() else None
R = dict(unit="person; [mean, low, high, people above 0, people]; 95% t interval over people", pooled=J("pooled.json"))
R["natview refits (member 1)"] = {k: v for k, v in J("refit_nat_m01_base_shift_h_crf_body.json").items() if k != "people"}; R["natview belt and same film (member 1, 21 people with a belt)"] = {k: v for k, v in (J("refit_nat_m01_belt_film.json") or {}).items() if k != "people"}
b, a, o = [np.array(J("refit_nat_m01_belt_film.json")[k]["people"]) for k in ("belt signal + size + rate + heart", "belt signal + size + rate", "own")]; R["heart on top of EEG and belt"] = tint(b - a)
n = J("refit_nat_m01_base_shift_h_crf_body.json"); g = lambda k: np.array(n[k]["people"]); R["heart on top of EEG and x (NATVIEW)"] = {k: tint(g(k + " + heart") - g(k)) for k in ("movement", "breath", "eye", "movement + breath + eye")}; print(R["heart on top of EEG and x (NATVIEW)"])
R["motion sensors, four of the five"] = J("cwl_held.json"); R["authors' R marks, the five"] = J("rmarks_held.json"); R["ds003768 by sleep stage (development set)"] = J("stages_rest.json"); R["rate against global signal, lags"] = {s: J(f"xcorr_{s}.json") for s in ("held", "nat", "ucl")}
u = [np.array(J(f"xcorr_{s}.json")["people_unfiltered"]) for s in ("held", "nat", "ucl")]; R["gain on unfiltered volumes"] = tint(np.concatenate(u)); print("unfiltered volumes", R["gain on unfiltered volumes"], [round(float(x.mean()), 4) for x in u])
e = {s: J(f"eeghr_{s}.json") for s in ("held", "nat", "ucl")}; R["EEG and heart rate"] = {k: dict(pooled=tint(np.concatenate([e[s][k] for s in e if e[s]])), sets={s: tint(e[s][k]) for s in e if e[s]}) for k in e["nat"]}; print(json.dumps(R["EEG and heart rate"], indent=0)[:1500])
R["heart rate from parts of the EEG"] = {s: J(f"hrband_{s}.json") for s in ("held", "nat", "ucl")}
ag = {}
for s in ("held", "nat", "ucl"):
    C = J(f"cheap_{s}.json")["agreement"]; ag.update(C)
f1, r1, f2 = [np.array([v[k] for v in ag.values()]) for k in (0, 1, 2)]; R["beat agreement"] = dict(columns=["F1 of the project's finder on the ECG alone against the saved beats", "r of the rate courses", "F1 of a separate forward-only tracker", "gain"], people=ag); print("people", len(ag), "| finder on ECG alone: F1 > .99:", int((f1 > .99).sum()), "> .97:", int((f1 > .97).sum()), "min", f1.min(), "| separate tracker: F1 > .98:", int((f2 > .98).sum()), "> .9", int((f2 > .9).sum()), "min", f2.min(), "median", np.median(f2))
ga = np.array([v[3] for v in ag.values()]); ok = (f1 > .99) & (r1 > .98); ok2 = ok & (f2 > .98); print("clean by both", int(ok2.sum()), tint(ga[ok2]), "others", tint(ga[~ok2]), "| clean", int(ok.sum()), tint(ga[ok])); R["gain where two finders agree (F1 > .99 and > .98)"] = tint(ga[ok2]); R["gain in the other people"] = tint(ga[~ok2])
R["exact causality of the inputs"] = {s: J(f"cheap_{s}.json").get("future") for s in ("held", "nat", "ucl")}
(OUT / "refute.json").write_text(json.dumps(R, indent=1)); print("COLLECT_DONE", (OUT / "refute.json").stat().st_size)
