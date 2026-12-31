"""All checks that need no fitting: exact causality of the inputs, other beat lists, shifts of the heart, still volumes, movement regressed out, statistics, signals, global signal, slow and fast.
    python cheap.py held|nat|ucl [part ...]"""
import sys, os; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from base import *
import numpy as np
SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]
name = sys.argv[1]; parts = sys.argv[2:]; D = Data(name); c, h = D.c, D.h; R = {}; short = lambda r: r.split(":")[-1]; rng = np.random.default_rng(0)
f = OUT / f"cheap_{name}.json"; R = json.loads(f.read_text()) if f.exists() else {}
score = lambda P, Y: c.corr(P, Y).mean()
def put(k, v, txt=""): R[k] = dict(people=[round(float(x), 5) for x in v], who=D.who, t=tint(v)); print(f"{k:46s} {show(v)}  {txt}", flush=True)
base = D.people(lambda i, t: score(t["e0"], t["y"]))
if not parts or "future" in parts:
    worst, lost, n = 0., 0, 0                                                                                       # every beat after the trigger of volume v is moved or dropped, inputs built again
    for i, t in D.T.items():
        r = D.runs[i]; b = h.beats(r)[0]; vols = D.VR[i][0]
        for v in rng.choice(np.arange(len(vols)), 12, replace=False):
            T0 = vols[v] * r["tr"]; keep = b[b <= T0]; fake = T0 + np.cumsum(rng.uniform(.45, 1.7, 2000)); H = D.mapof(i, D.rowsof(r, np.r_[keep, fake])); worst = max(worst, float(np.abs(H[:v + 1] - t["H"][:v + 1]).max())); lost = max(lost, float(np.abs(H[v + 1:] - t["H"][v + 1:]).max()) if v + 1 < len(H) else 0); n += 1
    R["future"] = dict(volumes=n, largest_change_up_to_v=worst, largest_change_after_v=lost); print("beats after volume v replaced:", R["future"])
if not parts or "beats" in parts:
    put("gain, saved beats", D.people(lambda i, t: score(t["e1"], t["y"])) - base); B = np.load(OUT / f"beats_{name}.npz") if (OUT / f"beats_{name}.npz").exists() else None; full = D.people(lambda i, t: score(t["e1"], t["y"])) - base
    for q in (.45, .7, 1.2, 2.2):
        g = D.people(lambda i, t: score(D.pred(i, D.mapof(i, D.rowsof(D.runs[i], h.beats(D.runs[i])[0], dead=q))), t["y"])) - base; put(f"gain, saved beats counted {q} s after R (locked: .2)", g, "minus saved " + show(g - full))
    for k in ("ecg_only", "online_pt"):
        if B is None: break
        g = D.people(lambda i, t: score(D.pred(i, D.mapof(i, D.rowsof(D.runs[i], B[f"{short(t['run'])}|{k}|t"]))), t["y"])) - base; put(f"gain, beats: {k}", g, "minus saved " + show(g - full))
    for src, label in (("cut", "own finder on the last 60 s before each moment"), ("online", "online (strictly forward)")):
        if not (OUT / f"{src}_{name}.npz").exists(): continue
        X = np.load(OUT / f"{src}_{name}.npz")
        def fit(i):
            x = X[short(D.T[i]["run"])]; n = D.runs[i]["n"]; return x[:n] if len(x) >= n else np.vstack([x, np.repeat(x[-1:], n - len(x), 0)])
        g = D.people(lambda i, t: score(D.pred(i, D.mapof(i, fit(i))), t["y"])) - base; put("gain, beats: " + label, g, "minus saved " + show(g - full))
        for j, n in ((0, "rate"), (1, "spread")): print("   r of the input course,", n, show(D.people(lambda i, t: np.corrcoef(fit(i)[30:, j], D.HR[i][30:, j])[0, 1])))

# ---------------------------------------------------------------- helpers for the later parts
def extra(i):
    """head movement of the scan on its volumes 12 on: fd, six parameters"""
    r = D.runs[i]; n = len(D.T[i]["y"])
    if name == "nat": z = extra.z = getattr(extra, "z", None) or np.load(OUT / "refute_x/nat_extra.npz"); k = short(r["run"]); fd, mo = z[f"{k}|fd"], z[f"{k}|motion"]
    elif name == "ucl": q = short(r["run"]); z = np.load(h.EV / f"ucl/fmri/sub-{int(q[3:5])}_run-1.npz", allow_pickle=True); fd, mo = z["fd"], z["motion"]
    else: return None
    return np.nan_to_num(fd[c.FIRST:c.FIRST + n].astype(float)), np.nan_to_num(mo[c.FIRST:c.FIRST + n].astype(float)), np.nan_to_num(fd.astype(float))
def resid(A, N): N = np.c_[np.ones(len(N)), N]; return A - N @ np.linalg.lstsq(N, A, rcond=None)[0]
def alone():
    S = {}; d = Path(D.s.get("alone") or "/data/out/g/alone_C1a")
    for g in sorted(d.glob("*.npz")):
        z = np.load(g); S.update({k[4:]: z[k].astype(float) for k in z.files if k.startswith("ens|") and k[4:] not in S})
    return S
def part(x): return not parts or x in parts
if part("shift"):
    for s in (-60, -45, -30, -20, -15, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 15, 20, 30, 45, 60):                      # + : the heart is taken s seconds LATER than allowed; - : earlier
        def g(i, t):
            k = int(round(s / D.runs[i]["tr"])); n = len(t["y"]); a, b = max(0, -k), min(n, n - k)
            if b - a < 40: return None
            P = t["E"][a:b] + t["H"][a + k:b + k] @ D.W[t["split"]]; return score(P, t["y"][a:b]) - score(t["e0"][a:b], t["y"][a:b])
        put(f"shift {s:+d} s, same weights", D.people(g))
if part("motion") and extra(next(iter(D.T))) is not None:
    gain = lambda sel: (lambda i, t: None if (m := sel(i)).sum() < 40 else score(t["e1"][m], t["y"][m]) - score(t["e0"][m], t["y"][m]))
    v = D.people(gain(lambda i: extra(i)[0] < .2)); share = D.people(lambda i, t: (extra(i)[0] < .2).mean()); put("still volumes (FD < .2 mm): gain", v, f"kept {share.mean():.2f} of the volumes")
    for lim in (.1,): v = D.people(gain(lambda i: extra(i)[0] < lim)); put(f"still volumes (FD < {lim} mm): gain", v)
    def calm(i): fd = extra(i)[2]; n = len(D.T[i]["y"]); big = np.convolve(fd > .2, np.ones(6), "full")[:len(fd)] > 0; return ~big[c.FIRST:c.FIRST + n]      # no movement above .2 mm in the volume and the 5 before it (10 s)
    v = D.people(gain(calm)); put("still for 10 s before the volume: gain", v)
    def nuis(i):
        fd, mo, full = extra(i); L = np.stack([np.r_[np.zeros(k), full][c.FIRST:c.FIRST + len(fd)] for k in range(6)], 1); d = np.r_[mo[:1] * 0, np.diff(mo, axis=0)]; return np.c_[mo, d, L]
    v0 = D.people(lambda i, t: score(resid(t["e0"], nuis(i)), resid(t["y"], nuis(i)))); v1 = D.people(lambda i, t: score(resid(t["e1"], nuis(i)), resid(t["y"], nuis(i)))); put("movement regressed out of both sides (18 courses): without heart", v0); put("movement regressed out of both sides: gain", v1 - v0)
    mv = D.people(lambda i, t: np.abs(np.corrcoef(np.c_[resid(D.HR[i][D.VR[i][1], :1], np.ones((len(t["y"]), 1))), extra(i)[0]].T)[0, 1])); put("size of r between heart rate and FD at the same volume", mv)
    fdm = D.people(lambda i, t: extra(i)[0].mean()); full = D.people(lambda i, t: score(t["e1"], t["y"]) - score(t["e0"], t["y"])); from scipy.stats import spearmanr; q = spearmanr(fdm, full); print("   gain against mean FD over people: rho %.2f p %.3f" % (q[0], q[1])); R["gain vs mean FD (Spearman)"] = [float(q[0]), float(q[1])]
if part("clean") and (OUT / f"beats_{name}.json").exists():
    Q = json.loads((OUT / f"beats_{name}.json").read_text()); on = json.loads((OUT / f"online_{name}.json").read_text()) if (OUT / f"online_{name}.json").exists() else {}; a = D.people(lambda i, t: Q[short(t["run"])]["ecg_only"]["f1"]); b = D.people(lambda i, t: Q[short(t["run"])]["ecg_only"]["r"]); full = D.people(lambda i, t: score(t["e1"], t["y"]) - score(t["e0"], t["y"]))
    o1 = D.people(lambda i, t: on[short(t["run"])]["f1"]) if on else a * np.nan
    R["agreement"] = {u: [round(float(x), 4), round(float(y), 4), round(float(z), 4), round(float(g), 4)] for u, x, y, z, g in zip(D.who, a, b, o1, full)}; print("person: F1 finder on the ECG alone, r of the rate, F1 forward tracker, gain"); [print("  ", u, v) for u, v in R["agreement"].items()]
    ok = (a > .99) & (b > .98); print("people with F1 > .99 and r > .98:", ok.sum(), "of", len(ok), "gain", show(full[ok]) if ok.sum() > 1 else "", "| the others", show(full[~ok]) if (~ok).sum() > 1 else full[~ok]); R["gain in cleanly read people"] = tint(full[ok]) if ok.sum() > 1 else None
if part("signals"):
    v = D.people(lambda i, t: c.corr(t["e1"], t["y"]) - c.corr(t["e0"], t["y"])); w0 = D.people(lambda i, t: c.corr(t["e0"], t["y"]))
    for k, s in enumerate(SIG): put(f"signal {s}: gain", v[:, k], f"without heart {w0[:, k].mean():.3f}")
if part("gsr"):
    # the global signal is the last column; it is taken out of the six regions
    glob = lambda A, g: resid(A[:, :6], g[:, None])
    f0 = lambda P: (lambda i, t: score(glob(t[P], t[P][:, 6]), glob(t["y"], t["y"][:, 6]))); a, b = D.people(f0("e0")), D.people(f0("e1")); put("regions, own predicted global taken out: without heart", a); put("regions, own predicted global taken out: gain", b - a)
    f1 = lambda P: (lambda i, t: score(glob(t[P], t["y"][:, 6]), glob(t["y"], t["y"][:, 6]))); a, b = D.people(f1("e0")), D.people(f1("e1")); put("regions given the measured global (partial r): without heart", a); put("regions given the measured global: gain", b - a)
    f2 = lambda P: (lambda i, t: score(t[P][:, :6], glob(t["y"], t["y"][:, 6]))); a, b = D.people(f2("e0")), D.people(f2("e1")); put("plain prediction against regions without global: gain", b - a, f"without heart {a.mean():.3f}")
    vv = D.people(lambda i, t: c.corr(glob(t["e1"], t["e1"][:, 6]), glob(t["y"], t["y"][:, 6])) - c.corr(glob(t["e0"], t["e0"][:, 6]), glob(t["y"], t["y"][:, 6])))
    for k in range(6): put(f"   {SIG[k]} without global: gain", vv[:, k])
    put("share of a region's variance that is the global signal", D.people(lambda i, t: (c.corr(t["y"][:, :6], t["y"][:, 6:]) ** 2).mean()))
if part("bands"):
    from scipy.signal import butter, sosfiltfilt
    def cutb(x, tr, lo, hi): s = butter(3, [b for b in (lo, hi) if b], btype="band" if lo and hi else ("low" if hi else "high"), fs=1 / tr, output="sos"); return sosfiltfilt(s, x, axis=0, padlen=min(30, len(x) - 2))
    for lo, hi, n in ((None, .02, "below .02 Hz"), (.02, .05, ".02 to .05 Hz"), (.05, .15, ".05 to .15 Hz")):
        g = lambda P: (lambda i, t: None if len(t["y"]) < 80 else score(cutb(t[P], D.runs[i]["tr"], lo, hi), cutb(t["y"], D.runs[i]["tr"], lo, hi))); a, b = D.people(g("e0")), D.people(g("e1")); p = D.people(lambda i, t: None if len(t["y"]) < 80 else (cutb(t["y"], D.runs[i]["tr"], lo, hi).var(0) / t["y"].var(0)).mean()); put(f"band {n}: gain", b - a, f"without heart {a.mean():.3f}; share of the fMRI variance {p.mean():.2f}")
if part("state"):
    def al(i): a = D.runs[i]["alert"]; return a[np.clip(D.VR[i][1] - 1, 0, len(a) - 1)]
    for n, q in (("less alert half of each scan", 0), ("more alert half of each scan", 1)):
        def g(i, t): a = al(i); m = (a > np.median(a)) == bool(q); return score(t["e1"][m], t["y"][m]) - score(t["e0"][m], t["y"][m])
        put(n + ": gain", D.people(g))
    if name == "nat":
        kind = lambda i: (lambda k: "rest" if "rest" in k else "checker" if "checker" in k else "films")(short(D.runs[i]["run"]).split("-", 2)[2])
        for q in ("rest", "checker", "films"): v0 = D.people(lambda i, t: score(t["e0"], t["y"]) if kind(i) == q else None); v1 = D.people(lambda i, t: score(t["e1"], t["y"]) if kind(i) == q else None); put(f"NATVIEW {q}: gain", v1 - v0, f"without heart {v0.mean():.3f}")
    from scipy.stats import spearmanr
    m = D.people(lambda i, t: al(i).mean()); full = D.people(lambda i, t: score(t["e1"], t["y"]) - score(t["e0"], t["y"])); q = spearmanr(m, full); print("   gain against the mean alertness of a person: rho %.2f p %.3f" % (q[0], q[1])); R["gain vs mean alertness (Spearman)"] = [float(q[0]), float(q[1])]
if part("shared"):
    AL = alone(); z = c.zs; have = all(t["run"] in AL for t in D.T.values()); print("heart-alone files cover all scans:", have)
    a = lambda t: AL[t["run"]]; put("heart alone r", D.people(lambda i, t: score(a(t), t["y"]))); put("r between CABLE without heart and heart alone predictions", D.people(lambda i, t: score(t["e0"], a(t))))
    def pr(x, y, g): return np.array([c.corr(resid(x[:, k:k + 1], g[:, k:k + 1]), resid(y[:, k:k + 1], g[:, k:k + 1]))[0] for k in range(7)]).mean()
    put("CABLE without heart, given the heart-alone prediction (partial r)", D.people(lambda i, t: pr(t["e0"], t["y"], a(t)))); put("heart alone, given CABLE without heart (partial r)", D.people(lambda i, t: pr(a(t), t["y"], t["e0"])))
    put("mean of the two z-scored predictions: gain over CABLE", D.people(lambda i, t: score(z(t["e0"]) + z(a(t)), t["y"]) - score(t["e0"], t["y"])))
    # what an input without any information would do at the same size: r falls by the factor sd(E) / sqrt(sd(E)^2 + sd(HW)^2)
    put("other person's heart: change of r", D.people(lambda i, t: score(t["o1"], t["y"]) - score(t["e0"], t["y"]))); put("expected from an uninformative input of that size", D.people(lambda i, t: (c.corr(t["E"], t["y"]) * t["E"].std(0) / np.sqrt(t["E"].var(0) + (t["o1"] - t["E"]).var(0))).mean() - score(t["e0"], t["y"])))
f.write_text(json.dumps(R)); print("CHEAP_DONE", name)
