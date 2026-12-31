"""Had the heart been compared with the fMRI of the five NeuroBOLT people before Part G? An older control of the project (rev2, report of 2026-12-14, members p_ecg and p_eogemg) covers all 22 people. Scored here with my own code from its saved predictions.
Second question: why did ECG, eye and muscle channels add only +.007 to CABLE then, and the heart alone +.036 now? The old four ECG numbers (rate of the last interval, RMSSD over 12 s, size of the R wave, its spread) go through my estimator, first member, trained on the 17.
EXPECTED BEFORE LOOKING: ECG-only model of the older control in the five: r .20 to .35, all five above zero. Its combination with CABLE in the five: +.003 to +.012, 4 or 5 of 5. Old numbers in my estimator: alone .30 to .40 (the new two numbers: .44), gain over the EEG +.02 to +.035 (new: +.036):
most of the difference between then and now is how the two were joined (a plain average then, fitted weights now), a smaller part is the beat finder and the numbers.
    python hc_earlier.py        one process"""
import json
import numpy as np
import hc_core as c
import hc_fit as f
from hc_mine import targets, summary

O = c.OUT / "old"; out = {}; Yt, P = targets(["nb"]); five = ["nb:" + s for s in c.HELD]; r_of = lambda d: c.per_person({k: c.corr(np.asarray(v, float), Yt[k]) for k, v in d.items()}, P)
z = np.load(O / "rev2_persubject.npz"); subs = sorted({p for p in P.values()}); assert len(subs) == 22
for nm, k in (("ecg_only", "D_C1a__phys_ecg"), ("ecg_eog_emg", "D_C1a__phys_ecg_plus_eogemg"), ("cable_then", "U_C1a__reg_frozen12__subject"), ("cable_plus_ecg_eog_emg", "U_C1a__cable_plus_phys_registered__subject")): out["their_file_" + nm] = dict(zip(subs, map(float, z[k])))
q = {}
for w in sorted(O.rglob("phys__p_ecg*.npz")):
    a = np.load(w); print(w.name, len(a.files), a.files[:3])
    for k in a.files:
        n = k.split("|")[-1].split("__")[-1]; s = k.split("|")[0].split("__")[0]
        if "p_ecg_eogemg" not in w.name and "c1b" not in k and f"nb:{n}" in Yt and a[k].shape == Yt[f"nb:{n}"].shape: q[f"nb:{n}"] = a[k]
if q: out["my_score_ecg_only"] = r_of(q)
for k, v in out.items(): print(f"{k:36s} 22 people {np.mean(list(v.values())):.4f} | the five {np.mean([v[p] for p in five]):.4f}", {p[3:]: round(v[p], 3) for p in five})
g = {p: out["their_file_cable_plus_ecg_eog_emg"][p] - out["their_file_cable_then"][p] for p in subs}; print("gain then: 22", summary(list(g.values())), "| the five", summary([g[p] for p in five]))
D = f.common("nb5"); G = f.eeg_maps("nb5", "m01", D); B = D["B"]; X = {}
for s in sum(f.split("nb5"), []):
    k = f.key(s); e = np.load(c.EV / f"phys/{s['run']}.npz")["ecg"].astype(float); n = len(c.read(s, ())[1]); e = np.vstack([e, np.full((max(0, n - len(e)), 4), np.nan)])[:n]; e[:, 1] = np.log(e[:, 1] + .005); e[:, 2:] = np.log(np.maximum(e[:, 2:], 1e-3)); X[k] = c.hold(e)
var = c.heart_var([X[k] for k in D["tr"] if np.isfinite(X[k]).any()]); Z = {k: np.nan_to_num(c.heart_z(x, var)) for k, x in X.items()}; new = D["H"]["saved"]; eeg = {}; f.run_one(D, {k: np.hstack([G[k], np.sqrt(.3) * D["A"][k] * G[k]]) for k in G}, 3e3, eeg, "x"); score = lambda o: r_of({k: o[f"te|x|{k}"] for k in D["te"]}); base = score(eeg); print("EEG, first member", round(np.mean(list(base.values())), 4))
for nm, cols in (("old four numbers", (0, 1, 2, 3)), ("old rate and variability", (0, 1)), ("new two numbers", None)):
    H = new if cols is None else {k: c.lagged(Z[k][:, list(cols)], D["row"][k], B) for k in Z}; res = {}
    for tag, E, L, HH in (("alone", None, (10., 30., 100., 300., 1000.), (1.,)), ("with EEG", {k: np.hstack([G[k], np.sqrt(.3) * D["A"][k] * G[k]]) for k in G}, (3e3,), c.HS)):
        best = None
        for l in L:
            for h in HH:
                o = {}; f.run_one(D, {k: (np.sqrt(h) * H[k] if E is None else np.hstack([E[k], np.sqrt(h) * H[k]])) for k in H}, l, o, "x"); s = f.inner_score(D, ["m"], {"m": o}, "x"); best = (s, l, h, o) if best is None or s > best[0] else best
        res[tag] = dict(inner=best[0], lam=best[1], h=best[2], people=score(best[3]))
    a, b = (np.mean(list(res[t]["people"].values())) for t in ("alone", "with EEG")); gg = summary([res["with EEG"]["people"][p] - base[p] for p in base]); out["my_estimator_" + nm.replace(" ", "_")] = dict(alone=float(a), with_eeg=float(b), gain=gg, detail=res); print(f"{nm:26s} alone {a:.4f} (lam {res['alone']['lam']:.0f}), with EEG {b:.4f} (h {res['with EEG']['h']:.0f}), gain {gg}", flush=True)
(c.OUT / "earlier.json").write_text(json.dumps(out, indent=1, default=float))
