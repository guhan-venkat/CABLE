"""Group maps, tests and comparisons from the person maps of maps.py. People are the units everywhere.

    python stats.py control SET DIR          DIR/control_SET.json: the maps made with other people's signals, ten donors each
    python stats.py set SET DIR              DIR/set_SET.json: everything inside one data set, and DIR/two_SET.npz: the person maps that the comparison of the two sets needs
    python stats.py both DIR OUT.json        the comparison of the two sets, and all numbers and averaged maps in one file, which the figure and the report read

Group map: mean of the Fisher z of the people, shown as r. t = mean / standard error over people. Threshold: false discovery rate .05 (Benjamini-Hochberg, two-sided p of the t
distribution) over all 26 x 22 x 31 = 17,732 cells of a map, or over the 22 x 31 = 682 cells when the nine posterior channels are averaged first.
Likeness of two maps: r over cells. Its interval: jackknife over people (one left out at a time, on Fisher z, both sets if two sets are compared).
Delays of peaks: interval from 2,000 draws of people with replacement (a peak position jumps, which a jackknife cannot handle)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist
SIG = ["cuneus", "heschl", "mfg", "precuneus", "putamen", "thalamus", "global"]; SETS = {"neurobolt": "C1a", "ds003768": "C3"}
CH = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fpz Fz Cz Pz POz Oz FT9 FT10 TP9 TP10".split(); POST = [6, 7, 8, 9, 14, 15, 19, 20, 21]      # P3 P4 O1 O2 P7 P8 Pz POz Oz, as in the alertness index
BAND = dict(delta=[0], theta=[1, 2], alpha=[4, 5], beta=[8, 9, 10], high=list(range(15, 22))); HZ = dict(delta="1-3", theta="3-7", alpha="9-13", beta="17-23", high="31-45")
r3 = lambda x: round(float(x), 3); tan = lambda z: np.tanh(np.mean(z, 0))
def tval(M): return M.mean(0) / (M.std(0, ddof=1) / np.sqrt(len(M)) + 1e-12)
def limit(t, n, q=.05):
    """smallest |t| that passes the false discovery rate over all cells of this map; infinity if none does"""
    p = np.sort(2 * tdist.sf(np.abs(t).ravel(), n - 1)); k = np.nonzero(p <= q * np.arange(1, p.size + 1) / p.size)[0]; return float(tdist.isf(p[k[-1]] / 2, n - 1)) - 1e-9 if len(k) else np.inf
def share(M): t = tval(M); c = limit(t, len(M)); return dict(any=r3((np.abs(t) >= c).mean()), up=r3((t >= c).mean()), down=r3((t <= -c).mean()), t_limit=round(c, 2) if np.isfinite(c) else None)
def like(a, b): return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
def ci(v): v = np.asarray(v, float); h = tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return [r3(v.mean()), r3(v.mean() - h), r3(v.mean() + h)]
def jack(f, *sets, link=np.arctanh, back=np.tanh):
    """estimate and 95% interval of f(person indices of set 1, of set 2, ...): one person left out at a time, set by set"""
    full = [np.arange(n) for n in sets]; e = link(f(*full)); v = 0.
    for k, n in enumerate(sets): a = np.array([link(f(*[np.delete(x, i) if j == k else x for j, x in enumerate(full)])) for i in range(n)]); v += (n - 1) / n * ((a - a.mean()) ** 2).sum()
    h = tdist.ppf(.975, min(sets) - 1) * np.sqrt(v); return [r3(back(e)), r3(back(e - h)), r3(back(e + h))]
def boot(f, n, B=2000):
    """estimate and 95% interval of f(person indices) over draws of people with replacement"""
    rng = np.random.default_rng(0); v = np.array([f(rng.integers(0, n, n)) for _ in range(B)]); return [r3(f(np.arange(n))), r3(np.percentile(v, 2.5)), r3(np.percentile(v, 97.5))]
def scalp(M): return M - M.mean(-3, keepdims=True)                     # only the differences between channels are left
def cell(M, i, D): t = tval(M); m = M[(slice(None), *i)]; return dict(channel=CH[i[0]], hz=f"{1 + 2 * i[1]}-{3 + 2 * i[1]}", delay=round(float(D[i[2]]), 2), r=r3(np.tanh(m.mean())), t=round(float(t[i]), 1), same_sign=int((np.sign(m) == np.sign(m.mean())).sum()))
def top(M, D): m = M.mean(0); return dict(up=cell(M, np.unravel_index(np.argmax(m), m.shape), D), down=cell(M, np.unravel_index(np.argmin(m), m.shape), D))
def peak(c, D, sign):
    """delay of the largest (sign 1) or smallest (-1) value of a course, between the rows by a parabola"""
    c = sign * np.asarray(c); k = int(np.argmax(c)); d = 0. if k in (0, len(c) - 1) else .5 * (c[k - 1] - c[k + 1]) / (c[k - 1] - 2 * c[k] + c[k + 1]); return float(D[k] + d * (D[1] - D[0]))
same = lambda x: x

def control(set_, d):
    C, M = np.load(f"{d}/control_{set_}.npz"), np.load(f"{d}/maps_{set_}.npz"); out = {}
    for a in ("pred", "real"):
        n, sd, big, sim, mean = [], [], [], [], []
        for k in sorted({int(q.split("|")[1]) for q in C.files if q.startswith(a + "|")}):
            X = C[f"{a}|{k}"].astype(np.float64)
            for s in range(7): t = tval(X[:, s]); n.append(int((np.abs(t) >= limit(t, len(X))).sum())); sd.append(t.std()); big.append(np.abs(X[:, s].mean(0)).max()); mean.append(np.abs(X[:, s].mean(0)).mean()); sim.append(like(X[:, s].mean(0), M[f"raw|{a}"][:, s].mean(0)))
        n = np.array(n).reshape(-1, 7); own = M[f"raw|{a}"].astype(np.float64); out[a] = dict(donors=len(n), maps=n.size, maps_with_any_cell=int((n > 0).sum()), cells_per_map=[int(np.median(n)), int(n.max())], of_cells=17732, sd_of_t=r3(np.mean(sd)), largest_abs_r=r3(np.max(big)), mean_abs_r=r3(np.mean(mean)), mean_abs_r_own=r3(np.mean([np.abs(own[:, s].mean(0)).mean() for s in range(7)])), likeness_with_own_map=[r3(np.mean(sim)), r3(np.min(sim)), r3(np.max(sim))])
        pooled = np.mean([C[f"{a}|{k}"].astype(np.float64) for k in range(len(n))], 0); out[a]["all_donors_averaged"] = dict(share={SIG[s]: share(pooled[:, s])["any"] for s in range(7)}, largest_abs_r=r3(np.abs(pooled.mean(0)).max()))
    json.dump(out, open(f"{d}/control_{set_}.json", "w"), indent=1); print(set_, json.dumps(out, indent=1))

def one_set(Z, name):
    D = Z["delay"]; n = len(Z["people"]); G = {k: Z[k].astype(np.float64) for k in Z.files if "|" in k}; P, R = G["raw|pred"], G["raw|real"]; o = dict(people=n, scans=int(Z["scans"].sum()), r_of_predictions={s: r3(v) for s, v in zip(SIG, Z["r"].mean(0))}); rng = np.random.default_rng(0)
    o["significant"] = {a: {s: share(M[:, j]) for j, s in enumerate(SIG) if np.isfinite(M[:, j]).all()} for a, M in G.items()}
    o["largest"] = {a: {s: top(G[a][:, j], D) for j, s in enumerate(SIG) if np.isfinite(G[a][:, j]).all()} for a in ("raw|pred", "raw|real", "rel|pred", "rel|real", "raw|pred_in", "raw|real_in") if a in G}
    # courses over delay, posterior channels
    o["courses"] = {}
    for a in ("raw|pred", "raw|real", "rel|pred", "rel|real", "body|pred", "body|real", "sham|pred", "sham|real", "raw|pred_in", "raw|real_in"):
        if a not in G: continue
        o["courses"][a] = {}
        for b, bins in BAND.items():
            o["courses"][a][b] = {}
            for j, s in enumerate(SIG):
                c = G[a][:, j][:, POST][:, :, bins].mean((1, 2))
                if not np.isfinite(c).all(): continue
                e = {}
                for w, sg in (("up", 1), ("down", -1)): k = int(np.argmax(sg * c.mean(0))); e[w] = dict(r=r3(np.tanh(c.mean(0)[k])), t=round(float(tval(c)[k]), 1), delay=boot(lambda i: peak(c[i].mean(0), D, sg), n), same_sign=int((sg * c[:, k] > 0).sum()))
                o["courses"][a][b][s] = dict(r=[r3(x) for x in np.tanh(c.mean(0))], t=[round(float(x), 1) for x in tval(c)], **e)
    # known facts: alpha 5 to 8 s (late); the early window was set after a first look at the maps
    win = dict(early=[1, 2, 3, 4], late=[5, 6, 7, 8]); o["windows"] = {k: [round(float(D[v[0]]), 2), round(float(D[v[-1]]), 2)] for k, v in win.items()}
    o["facts"] = {a: {b: {w: {s: (lambda c: ci(c) + [int((np.sign(c) == np.sign(c.mean())).sum())])(G[a][:, j][:, POST][:, :, bins][:, :, :, q].mean((1, 2, 3))) for j, s in enumerate(SIG) if np.isfinite(G[a][:, j]).all()} for w, q in win.items()} for b, bins in BAND.items()} for a in ("raw|pred", "raw|real", "rel|pred", "rel|real", "raw|pred_in", "raw|real_in", "body|pred", "body|real", "heart|pred", "heart|real", "sham|pred", "sham|real") if a in G}
    # question 2: model map against real map
    o["model_vs_real"] = {}
    halves = [rng.permutation(n) for _ in range(500)]
    for tag, A, B in (("raw", P, R), ("in", G["raw|pred_in"], G["raw|real_in"]), ("rel", G.get("rel|pred"), G.get("rel|real")), ("body", G["body|pred"], G["body|real"]), ("scalp", scalp(P), scalp(R))):
        if A is None: continue
        o["model_vs_real"][tag] = {}
        for j, s in enumerate(SIG):
            a, b = A[:, j].reshape(n, -1), B[:, j].reshape(n, -1)
            if not np.isfinite(a).all(): continue
            own = np.array([[like(a[i], b[k]) for k in range(n)] for i in range(n)]); d = np.arctanh(np.diag(own)); oth = np.arctanh(np.where(np.eye(n, dtype=bool), np.nan, own)); h = np.array([[like(a[q[: n // 2]].mean(0), b[q[n // 2:]].mean(0)), like(b[q[: n // 2]].mean(0), b[q[n // 2:]].mean(0))] for q in halves]).mean(0)
            o["model_vs_real"][tag][s] = dict(group=jack(lambda i: like(a[i].mean(0), b[i].mean(0)), n), one_person=[r3(np.tanh(x)) for x in ci(d)], minus_other_people=ci(d - np.nanmean(oth, 0)), better_than_others=int((d > np.nanmean(oth, 0)).sum()), half_model_other_half_real=r3(h[0]), half_real_other_half_real=r3(h[1]), slope=r3(np.polyfit(np.tanh(a.mean(0)), np.tanh(b.mean(0)), 1)[0]), same_sign_where_real_significant=r3((np.sign(a.mean(0)) == np.sign(b.mean(0)))[np.abs(tval(b)) >= limit(tval(b), n)].mean()) if np.isfinite(limit(tval(b), n)) else None)
    o["model_vs_real"]["matrix_raw"] = [[r3(like(P[:, i].mean(0), R[:, j].mean(0))) for j in range(7)] for i in range(7)]; o["model_vs_real"]["matrix_in"] = [[r3(like(G["raw|pred_in"][:, i].mean(0), G["raw|real_in"][:, j].mean(0))) for j in range(6)] for i in range(6)]
    # question 4: thalamus minus the mean of the four cortical signals, person by person
    cx = [0, 1, 2, 3]; T = {a: G[a][:, 5] - G[a][:, cx].mean(1) for a in ("raw|pred", "raw|real", "rel|pred", "rel|real", "body|pred", "body|real") if a in G}; o["thalamus_minus_cortex"] = {a: dict(share=share(v), largest=top(v, D), bands={b: {w: ci(v[:, POST][:, :, bins][:, :, :, q].mean((1, 2, 3))) + [int((v[:, POST][:, :, bins][:, :, :, q].mean((1, 2, 3)) > 0).sum())] for w, q in win.items()} for b, bins in BAND.items()}) for a, v in T.items()}
    o["thalamus_minus_cortex"]["model_vs_real"] = jack(lambda i: like(T["raw|pred"][i].mean(0), T["raw|real"][i].mean(0)), n); o["thalamus_minus_cortex"]["likeness_of_maps_thalamus_cortex"] = {a: [r3(like(G[a][:, 5].mean(0), G[a][:, j].mean(0))) for j in range(7)] for a in ("raw|pred", "raw|real")}
    al = lambda a, j, i: AL[a][j][i].mean(0); AL = {a: {j: G[a][:, j][:, POST][:, :, BAND["alpha"]].mean((1, 2)) for j in (0, 5)} for a in ("raw|pred", "raw|real", "raw|pred_in", "raw|real_in", "rel|pred", "rel|real") if a in G}; o["alpha_timing"] = {a: dict(thalamus_up=boot(lambda i: peak(al(a, 5, i), D, 1), n), cuneus_down=boot(lambda i: peak(al(a, 0, i), D, -1), n), thalamus_earlier_by=boot(lambda i: peak(al(a, 0, i), D, -1) - peak(al(a, 5, i), D, 1), n)) for a in ("raw|pred", "raw|real", "raw|pred_in", "raw|real_in", "rel|pred", "rel|real") if a in G}
    # drowsy and alert people: theta and delta against the global signal
    order = np.argsort(Z["alert"]); k3 = n // 3; o["drowsy_alert"] = {w: {a: {b: dict(drowsiest_third=ci((v := G[a][:, 6][:, :, bins][:, :, :, q].mean((1, 2, 3)))[order[:k3]]), most_alert_third=ci(v[order[-k3:]]), rank_corr=r3((c := np.corrcoef(np.argsort(order), np.argsort(np.argsort(v)))[0, 1])), p=float(f"{2 * tdist.sf(abs(c) * np.sqrt((n - 2) / (1 - c * c)), n - 2):.2g}")) for b, bins in BAND.items()} for a in ("raw|pred", "raw|real")} for w, q in (("early", win["early"]), ("rows 4 6 8 10", [4, 6, 8, 10]))}
    o["checks"] = {f"{x} against raw|{x.split('|')[1]}": {s: r3(like(G[x][:, j].mean(0), G["raw|" + x.split("|")[1]][:, j].mean(0))) for j, s in enumerate(SIG)} for x in ("flat|pred", "flat|real", "body|pred", "body|real", "sham|pred", "sham|real", "rel|pred", "rel|real") if x in G}; o["size"] = {x: {s: r3(np.abs(np.tanh(G[x][:, j].mean(0))).mean()) for j, s in enumerate(SIG)} for x in ("raw|pred", "raw|real", "body|pred", "body|real", "heart|pred", "heart|real", "sham|pred", "sham|real") if x in G}; o["checks"]["nostate against pred"] = {s: r3(like(G["raw|nostate"][:, j].mean(0), P[:, j].mean(0))) for j, s in enumerate(SIG)}
    o["left_over"] = {s: dict(likeness_with_real=r3(like(G["raw|left"][:, j].mean(0), R[:, j].mean(0))), mean_abs_r=[r3(np.abs(np.tanh(R[:, j].mean(0))).mean()), r3(np.abs(np.tanh(G["raw|left"][:, j].mean(0))).mean())], largest=top(G["raw|left"][:, j], D)) for j, s in enumerate(SIG)}
    return o, G, D

def small(G, D):
    """averaged maps for the figure and the data file"""
    k = lambda x: np.rint(np.asarray(x) * 1000).astype(int).tolist(); o = {}
    for a, nm in (("raw|pred", "model"), ("raw|real", "measured"), ("rel|pred", "model_relative"), ("rel|real", "measured_relative")):
        M = G[a]; Q = M[:, :, POST].mean(2); n = len(M); t = tval(Q); o[nm] = dict(**({} if a[:3] == "rel" else dict(r1000=k(tan(M)))), posterior_r1000=k(tan(Q)), posterior_t10=np.rint(t * 10).astype(int).tolist(), posterior_t_limit=[r3(limit(t[j], n)) for j in range(7)])
        for tag, j, bins, d in (("alpha, visual cortex, 8 s", 0, BAND["alpha"], 8.05), ("alpha, thalamus, 4 s", 5, BAND["alpha"], 4.05), ("theta, global signal, 4 s", 6, BAND["theta"], 4.05)):           # the scalp maps of the figure: threshold over 26 channels
            v = M[:, j][:, :, bins][..., int(np.argmin(np.abs(D - d)))].mean(2); t = tval(v); o[nm].setdefault("scalp", {})[tag] = dict(r=[r3(x) for x in tan(v)], t=[round(float(x), 1) for x in t], delay_s=d, channels_significant=int((np.abs(t) >= limit(t, n)).sum()))
    return o
TWO = ["raw|pred", "raw|real", "raw|pred_in", "raw|real_in", "rel|pred", "rel|real"]
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "control": control(*sys.argv[2:4]); sys.exit()
    if mode == "set":
        set_, d = sys.argv[2:4]; res, G, D = one_set(np.load(f"{d}/maps_{set_}.npz"), set_); f = Path(f"{d}/control_{set_}.json"); res["control"] = json.loads(f.read_text()) if f.exists() else None
        json.dump(dict(numbers=res, maps=small(G, D), delay=[round(float(x), 2) for x in D]), open(f"{d}/set_{set_}.json", "w")); np.savez(f"{d}/two_{set_}.npz", **{k: G[k].astype(np.float16) for k in TWO}); print("SET_DONE", set_); sys.exit()
    d, out = sys.argv[2:4]; J = {k: json.loads(Path(f"{d}/set_{s}.json").read_text()) for k, s in SETS.items()}; A, B = [{k: v.astype(np.float64) for k, v in np.load(f"{d}/two_{s}.npz").items()} for s in SETS.values()]; na, nb = len(A[TWO[0]]), len(B[TWO[0]]); X = {}; D = J["neurobolt"]["delay"]; assert D == J["ds003768"]["delay"]
    for tag, a, b in (("model, model", "raw|pred", "raw|pred"), ("measured, measured", "raw|real", "raw|real"), ("model neurobolt, measured ds003768", "raw|pred", "raw|real"), ("measured neurobolt, model ds003768", "raw|real", "raw|pred"), ("model, model, global removed", "raw|pred_in", "raw|pred_in"), ("measured, measured, global removed", "raw|real_in", "raw|real_in"), ("model, model, relative power", "rel|pred", "rel|pred"), ("measured, measured, relative power", "rel|real", "rel|real")):
        X[tag] = {s: jack(lambda i, k: like(A[a][i, j].mean(0), B[b][k, j].mean(0)), na, nb) for j, s in enumerate(SIG) if np.isfinite(A[a][:, j]).all()}
    both22 = [i for i, c in enumerate(CH) if c not in ("Fpz", "POz", "FT9", "FT10")]                      # these four are not in the cap of ds003768 and were interpolated there
    for tag, a, b, f in (("model, model, 22 channels recorded in both", "raw|pred", "raw|pred", lambda m: m[both22]), ("measured, measured, 22 channels recorded in both", "raw|real", "raw|real", lambda m: m[both22]), ("model, model, scalp pattern only", "raw|pred", "raw|pred", lambda m: scalp(m[both22])), ("measured, measured, scalp pattern only", "raw|real", "raw|real", lambda m: scalp(m[both22])), ("model neurobolt, measured ds003768, scalp pattern only", "raw|pred", "raw|real", lambda m: scalp(m[both22]))):
        X[tag] = {s: jack(lambda i, k: like(f(A[a][i, j].mean(0)), f(B[b][k, j].mean(0))), na, nb) for j, s in enumerate(SIG)}
    dif = lambda M: M[:, 5] - M[:, :4].mean(1); X["thalamus minus cortex"] = {a: jack(lambda i, k: like(dif(A[a])[i].mean(0), dif(B[a])[k].mean(0)), na, nb) for a in ("raw|pred", "raw|real")}
    X["every signal against every signal (rows neurobolt, columns ds003768)"] = {a: [[r3(like(A[a][:, i].mean(0), B[a][:, j].mean(0))) for j in range(7)] for i in range(7)] for a in ("raw|pred", "raw|real")}
    o = dict(what="Correlation of fMRI signals (predicted by CABLE for unseen people, and measured) with scalp log power. maps: signals x channels x bands x delays, r x 1000. Made by jne/patterns/maps.py and stats.py", signals=SIG, channels=CH, posterior=[CH[i] for i in POST], band_low_hz=[1 + 2 * i for i in range(22)], delay_s=D, bands_hz=HZ, numbers={k: v["numbers"] for k, v in J.items()}, from_raw_files={k: json.loads(q.read_text()) for k, v in SETS.items() if (q := Path(f"{d}/ref_{v}.json")).exists()}, two_sets=X, maps={k: v["maps"] for k, v in J.items()})
    Path(out).write_text(json.dumps(o, separators=(",", ":"))); print("wrote", out, Path(out).stat().st_size // 1000, "kB")
