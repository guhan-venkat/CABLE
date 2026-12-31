"""The same estimator on the heart alone (no EEG): 2 numbers x 20 functions of the delay.
    python hc_alone.py SET BEATS       SET: nb (each of 22 people left out), nb5 (train 17, test 5), ucl (train nb+rest), rest (the 11 folds of people), nat (8 folds of people); BEATS: saved or own
Only the ratio lambda / h matters here; it is picked by leave-one-person-out inside the training people. No r of a test person is printed."""
import hashlib, json, sys, time
import numpy as np
import hc_core as c

RATIO = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)


def load(s, beats):
    f = s["file"]
    with np.load(f, allow_pickle=False) as z:
        if s["set"] == "nb": n = len(np.load(c.EV / f"cache/{s['run']}.npz")["valid"]); y = np.load(c.EV / f"mel/{s['run']}.npz")["Ynb"].astype(np.float64)
        else: n = len(z["valid"]); y = z["Ynb"].astype(np.float64)
    d = c.EV / "heart" if beats == "saved" else c.OUT / "beats"
    return dict(sub=s["sub"], set=s["set"], run=s["run"], row=c.rows(s, n, len(y)), Y=c.zs(y[c.FIRST:]), x=c.hold(c.heart_numbers(np.load(d / s["set"] / f"{s['run']}.npz")["t"], n)))


def folds(name, R):
    P = sorted({r["sub"] for r in R if r["set"] == ("nb" if name in ("nb", "nb5") else name)})
    if name == "nb": return [[p] for p in P]
    if name == "nb5": return [["nb:" + p for p in c.HELD]]
    if name == "ucl": return [P]
    if name == "nat": return [[p for k, p in enumerate(P) if k % 8 == q] for q in range(8)]
    return [sorted({"rest:" + n.split("-scan")[0] for n in s["test"]}) for s in json.loads((c.FOLDS / "c3_folds.json").read_text())["folds"]]


if __name__ == "__main__":
    name, beats = sys.argv[1], sys.argv[2]; B = c.lag_functions(); t0 = time.time()
    R = [load(s, beats) for d in {"nb": ("nb",), "nb5": ("nb",), "ucl": ("nb", "rest", "ucl"), "rest": ("rest",), "nat": ("nat",)}[name] for s in c.scans(d)]
    K = [f"{r['set']}:{r['run']}" for r in R]; out, info = {}, dict(picked=[], inner=[], var=[], people=[])
    for te in folds(name, R):
        tr = [i for i, r in enumerate(R) if r["sub"] not in te and not (name == "ucl" and r["set"] == "ucl")]; tt = [i for i, r in enumerate(R) if r["sub"] in te]
        var = c.heart_var([R[i]["x"] for i in tr]); H = {i: c.lagged(c.heart_z(R[i]["x"], var), R[i]["row"], B) for i in tr + tt}; per = {i: R[i]["sub"] for i in tr}; sc, w = [], []
        for l in RATIO:
            b, wo = c.fit_all({i: H[i] for i in tr}, {i: R[i]["Y"] for i in tr}, per, l); w.append(b)
            sc.append(float(np.mean(list(c.per_person({i: c.corr(H[i] @ wo[per[i]], R[i]["Y"]) for i in tr}, per).values()))))
        j = int(np.argmax(sc)); info["picked"].append(RATIO[j]); info["inner"].append([round(x, 5) for x in sc]); info["var"].append([float(x) for x in var]); info["people"].append(te)
        for i in tt:
            out[f"heart|{K[i]}"] = (H[i] @ w[j]).astype(np.float32)
            o = [q for q in tt if R[q]["sub"] != R[i]["sub"] and len(H[q]) == len(H[i])]
            if o and name != "nat": out[f"other|{K[i]}"] = np.stack([H[q] @ w[j] for q in o]).astype(np.float32)
    f = c.OUT / f"alone_{name}_{beats}.npz"; np.savez(f, **out); info["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest(); info["written"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    f.with_suffix(".json").write_text(json.dumps(info, indent=1)); print(name, beats, len(R), "scans", len(info["people"]), "splits; picked lambda / h", info["picked"], "inner r of the training people", [max(x) for x in info["inner"]][:4], f"{time.time() - t0:.0f} s", flush=True)
