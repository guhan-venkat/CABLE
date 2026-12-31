"""Every number of the Results, straight from the result files.   python3 number_sheet.py > NUMBERS.md      (plain Python, no packages)
diff(a, b): mean of a - b over people, 95% t interval, people above zero."""
import json, math, os, statistics as st
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results/"); J = lambda f: json.load(open(R + f)) if os.path.exists(R + f) else None
class _T(dict):
    """two-sided 5% point of Student's t for any number of degrees of freedom (Simpson's rule and bisection)"""
    def __missing__(self, v):
        c = math.exp(math.lgamma((v + 1) / 2) - math.lgamma(v / 2)) / math.sqrt(v * math.pi); f = lambda x: c * (1 + x * x / v) ** (-(v + 1) / 2)
        def half(x, n=2000): h = x / n; return h / 3 * (f(0) + f(x) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, n)))
        lo, hi = 0., 20.
        while hi - lo > 1e-6: q = (lo + hi) / 2; lo, hi = (q, hi) if half(q) < .475 else (lo, q)
        self[v] = lo; return lo
T = _T()
m = st.mean; mm = lambda M: [m(r) for r in M]
def diff(a, b): d = [x - y for x, y in zip(a, b)]; n = len(d); h = T[n - 1] * st.stdev(d) / math.sqrt(n); return f"{m(d):+.4f} [{m(d)-h:+.4f}, {m(d)+h:+.4f}] {sum(x > 0 for x in d)}/{n}"
def ci(a): n = len(a); h = T[n - 1] * st.stdev(a) / math.sqrt(n); return f"{m(a):.4f} [{m(a)-h:.4f}, {m(a)+h:.4f}]"
def rr(a, b): ma, mb = m(a), m(b); return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
def models(f, title, sub=None):
    d = J(f)
    if not d: return
    P = d["people"]; keep = [i for i, p in enumerate(P) if not sub or p in sub]; r = {k: [mm(v)[i] for i in keep] for k, v in d["r"].items()}; print(f"\n### {title}: {len(keep)} people")
    for k, v in r.items(): print(f"- {k}: {ci(v)}, range {min(v):.2f} to {max(v):.2f}" + (f"; cable minus it {diff(r['cable'], v)}; r of accuracies {rr(r['cable'], v):.2f}" if k != "cable" else "; signals " + " ".join(f"{s} {m(x[j] for i, x in enumerate(d['r'][k]) if i in keep):.3f}" for j, s in enumerate(d["signals"]))))
HELD = {"sub07", "sub11", "sub16", "sub18", "sub21"}
print("# Numbers of the Results, made by number_sheet.py from ../results\n\n## 1. New people"); d = J("new_people_neurobolt.json"); norm = lambda p: p.split(":")[-1]
models("new_people_neurobolt.json", "NeuroBOLT, left out one by one"); models("new_people_neurobolt.json", "the five kept aside", {p for p in d["people"] if norm(p) in HELD}); models("new_people_neurobolt.json", "the 17 development people", {p for p in d["people"] if norm(p) not in HELD}); models("new_people_ds000116.json", "ds000116, six folds"); models("new_people_ds003768.json", "ds003768 rest, 11 folds")
b = J("benchmark.json"); print("\n### benchmark split, 64 regions"); [print(f"- {k}: {m(mm(v)):.4f}; scans " + " ".join(f"{x:.3f}" for x in mm(v))) for k, v in b["r"].items()]; print("- published UnEBOLT", b["published_unebolt"], "; regions where cable is ahead:", sum(m(s[j] for s in b["r"]["cable"]) > m(s[j] for s in b["r"]["unebolt"]) for j in range(64)))
print("\n## 2. Inputs"); s = J("swap_people.json"); arm = lambda n, S=("C3", "C1a"): [v for q in S for v in s[n][q].values()] if n in s and all(q in s[n] for q in S) else None
for n in s: print(f"- {n}: " + "; ".join(f"{q} {m(list(s[n][q].values())):.4f} ({len(s[n][q])})" for q in s[n]))
for a, c in (("maps_est", "morlet_est"), ("maps_mlp", "morlet_mlp"), ("maps_est", "maps_mlp"), ("maps_est", "maps_sgd"), ("maps_est", "maps_ridge"), ("maps_est", "siren_m01"), ("maps_est", "sparcnet_m01"), ("siren_m01", "siren"), ("sparcnet_m01", "sparcnet"), ("maps_est", "fine_est"), ("maps_mlp", "fine_mlp"), ("siren_ea", "siren"), ("sparcnet_ea", "sparcnet")):
    if arm(a) and arm(c): print(f"- {a} minus {c}: both {diff(arm(a), arm(c))}; ds003768 {diff(arm(a, ('C3',)), arm(c, ('C3',)))}; NeuroBOLT {diff(arm(a, ('C1a',)), arm(c, ('C1a',)))}")
if arm("siren_m01") and arm("siren"): print("- D1 networks on maps minus networks on EEG:", diff([(x + y) / 2 for x, y in zip(arm("siren_m01"), arm("sparcnet_m01"))], [(x + y) / 2 for x, y in zip(arm("siren"), arm("sparcnet"))]))
a = J("ablate_both.json"); base = a["base"]; print("\n### one ingredient removed, 54 people"); [print(f"- {k}: {m(v.values()):.4f}; loss {diff([base[u] for u in base], [v[u] for u in base])}") for k, v in a.items() if k != "base" and set(v) >= set(base)]
l = J("lodo_people.json"); print("\n### whole sets left out, 119 people"); [print(f"- {k}: {m(v):.4f}") for k, v in l["r"].items()]
for x, y in (("lodo/maps_est", "lodo/maps_mlp"), ("lodo/maps_est", "lodo/maps_mlps"), ("lodo/maps_est", "lodo/fine_est"), ("cv8/maps_est", "cv8/fine_est"), ("cv8/maps_est", "cv8/maps_mlp")):
    if x in l["r"] and y in l["r"]: print(f"- {x} minus {y}: {diff(l['r'][x], l['r'][y])}")
c = J("people_curve.json"); print("\n### number of training people")
for n in ("8", "16", "32", "64", "all"):
    g = [k for k in c["r"] if k.endswith("/est")]; break
print("- sizes", c["sizes"], "arms", list(c["r"])[:20])
for t in ("h1", "h2", "k2a", "k2b"):
    h = J(f"newsites_{t}.json")
    if h:
        base = h.get("primary") or "CABLE"; print(f"\n### {t}: {h['set']}, {len(h['people'])} people; the better MEL version is '{h['better_mel']}'")
        for k, v in h["r"].items(): print(f"- {k}: {ci(mm(v))}" + (f"; {base} minus it {diff(mm(h['r'][base]), mm(v))}" if k != base else ""))
        print("- Holm:", {k: round(v, 5) for k, v in h["holm"].items()})
        for k, v in (h.get("both_sites") or {}).items(): print(f"- both new sites, 33 people, CABLE minus {k}: {v}")
h = J("newsites_l1.json")
if h: print("\n### ds000116 as the sixth left-out set, everything on CABLE's maps"); [print(f"- {k}: {ci(mm(v))}") for k, v in h["r"].items()]; [print(f"- {k}: {v}") for k, v in h["tests"].items()]
h = J("sites_people.json")
if h: print("\n### sites against people, 136 people"); [print(f"- {k} site(s) or everyone: {ci(v)}") for k, v in h["r"].items()]; [print(f"- {k}: {v}") for k, v in h["tests"].items()]; print("- one training site > tested on:", {k: round(v, 3) for k, v in h["single"].items()})
h = J("newsites_h3.json")
if h:
    print("\n### h3: five sets left out, 119 people, everything on CABLE's maps"); [print(f"- {k}: {ci(mm(v))}") for k, v in h["r"].items()]
    for k, v in h["tests"].items(): print(f"- linear minus {'the mean of both networks, ' + k if ' on ' not in k else k}: {v['mean']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}] {v['ahead']}/{v['n']}, p {v['p']:.5f}")
print("\n## 3. Heart, breathing, eye"); pool = []
for f in ("held", "nat", "ucl", "sleep", "C1a", "C1a_dev", "C3_dev"):
    h = J(f"heart/score_{f}.json")
    if h:
        for k, v in h.items(): x = list(v["people"].values()); print(f"- {f} ({k}): {m(p[0] for p in x):.4f} -> {m(p[1] for p in x):.4f}, {diff([p[1] for p in x], [p[0] for p in x])}; by signal {v['by_signal']}" + (f"; heart of another person {ci(list(v['other_heart'].values()))}" if "other_heart" in v else "")); pool += x if f in ("held", "nat", "ucl") else []
print("- pooled, 43 people:", diff([p[1] for p in pool], [p[0] for p in pool]))
for f in ("breath", "eye"):
    h = J(f"inputs/natview_{f}.json"); r = {k: mm(v) for k, v in h["r"].items()}; print(f"- NATVIEW {f}: {h['runs']} runs, {len(h['people'])} people; " + "; ".join(f"{k} {m(v):.4f}" for k, v in r.items()))
    for x, y in (("eeg+heart", "eeg"), ("eeg+heart+breath", "eeg+heart"), ("eeg+heart+breath+eye", "eeg+heart+breath"), ("eeg+heart+breath+eye", "heart+breath+eye"), ("eeg+heart+breath", "heart+breath"), ("eeg+heart+breath+eye", "eeg")):
        if x in r and y in r: print(f"  - {x} minus {y}: {diff(r[x], r[y])}")
print("\n## 4. Gaps, final model")
for f in ("natview", "ucl", "neurobolt", "ds003768", "ds000116"):
    g = J(f"final/gap_{f}.json")
    if g:
        for t, v in g.items():
            if "with" in v["r"]: r = v["r"]; print(f"- {f} {t}, {len(v['people'])} people: " + "; ".join(f"{k} {m(x):.3f}" for k, x in r.items() if not any(q in k for q in ("line", "cubic", "lomb"))) + f"; with minus fMRI alone {diff(r['with'], r['fMRI alone'])}; with minus without {diff(r['with'], r['without']) if 'without' in r else '-'}; personal {diff(r['with'], r['with, population weights'])}; cover {v['cover']:.3f}")
print("\n## 5. Known fMRI of the person, final model")
for f in ("natview", "neurobolt", "ds003768", "ds000116", "ucl", "sleep"):
    g = J(f"final/known_{f}.json")
    if g: [print(f"- {f} {t}, {len(v['people'])} people: population {m(v['r']['population']):.4f}, final {m(v['r']['fin']):.4f}, {diff(v['r']['fin'], v['r']['population'])}; first version {diff(v['r']['full'], v['r']['population'])}") for t, v in g.items()]
for f in ("ds003768", "neurobolt", "ds000116"):
    g = J(f"final/known0_{f}.json")
    if g: [print(f"- without the heart, {f} {t}, {len(v['people'])} people: population {m(v['r']['population']):.4f}, final {m(v['r']['fin']):.4f}, {diff(v['r']['fin'], v['r']['population'])}") for t, v in g.items()]
print("\n## 6. Without the global signal (six regions; not planned)")
for f in ("noglobal/noglobal_neurobolt", "noglobal/noglobal_ds003768", "noglobal_ds000116"):
    d = J(f"{f}.json"); r = {k: mm(v) for k, v in d["r"].items()}; print(f"- {f}, {len(d['people'])} people: " + "; ".join(f"{k} {ci(v)}" + ("" if k == "cable" else f", cable minus it {diff(r['cable'], v)}") for k, v in r.items()))
s = J("noglobal/swap_people.json")
for a, c in (("maps_est", "morlet_est"), ("fine_est", "maps_est"), ("maps_est", "maps_mlp"), ("maps_est", "siren_m01"), ("maps_est", "sparcnet_m01"), ("siren_m01", "siren"), ("sparcnet_m01", "sparcnet"), ("siren_ea", "siren"), ("sparcnet_ea", "sparcnet")):
    if a in s and c in s and all(q in s[a] and q in s[c] for q in ("C3", "C1a")): x, y = ([v for q in ("C3", "C1a") for _, v in sorted(s[n][q].items())] for n in (a, c)); print(f"- swap test: {a} minus {c} {diff(x, y)}")
print("\n## 6b. Without the heart (heart rate regressed out of prediction and fMRI; not planned)")
for f in ("neurobolt", "ds003768", "ds000116"):
    d = J(f"noheart_{f}.json")
    if d:
        for way, R_ in d["r"].items(): r = {k: mm(v) for k, v in R_.items()}; print(f"- {f}, {way}: " + "; ".join(f"{k} {ci(v)}" + ("" if k == "cable" else f", cable minus it {diff(r['cable'], v)}") for k, v in r.items()))
print("\n## 6c. Heart rate alone with a published curve, nothing trained")
for f in ("neurobolt", "ds003768", "ds000116", "ucl", "natview"):
    d = J(f"curves/{f}.json")
    if d: print(f"- {f}, {len(d['people'])} people: " + "; ".join(f"{k} {ci(mm(v))}" for k, v in d["r"].items()))
h = J("heart_ds000116.json")
if h:
    for k, v in h.items(): x = list(v["people"].values()); print(f"- heart as second input, ds000116 ({k}): {m(q[0] for q in x):.4f} -> {m(q[1] for q in x):.4f}, {diff([q[1] for q in x], [q[0] for q in x])}")
for f in ("neurobolt", "ds003768"):
    d = J(f"regions64_{f}.json")
    if d: print(f"\n### all 64 regions, {f}"); [print(f"- {k}: {v}") for k, v in d["tests"].items()]
print("\n## 7. Alertness")
for f in ("neurobolt", "rest", "sleep"):
    d = J(f"alertness/{f}.json"); r = d["r"]; flat = lambda v: v if not isinstance(v[0], list) else mm(v); r = {k: flat(v) for k, v in r.items()}; print(f"- {f}, {len(d['people'])} people: " + "; ".join(f"{k} {m(v):.4f}" + ("" if k == "fixed" else f", minus fixed {diff(v, r['fixed'])}") for k, v in r.items()))
