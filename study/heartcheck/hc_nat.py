"""My frozen model (hc_core.py, unchanged) on NATVIEW as well, so that all 43 people of the pooled test are rebuilt: first member, first-day runs, 8 folds of people inside the set. g = 0 only (the project picked g = 0 in every fold).
    EVIDENCE=/data/lodo/ev FOLDS=/data/lodo/folds python hc_nat.py        one process, about 1.2 GB; features go through a file on disk; waits when the machine has less than 5 GB free"""
import json, os, time
open("/proc/self/oom_score_adj", "w").write("1000")          # if memory runs out, this job goes first
import numpy as np
import hc_core as c
import hc_alone as a
from hc_mine import targets, summary


def room(gb=5):
    while True:
        m = {x.split(":")[0]: int(x.split()[1]) for x in open("/proc/meminfo")}["MemAvailable"] / 1e6
        if m > gb: return
        print("waiting,", round(m, 1), "GB free", flush=True); time.sleep(20)


t0 = time.time(); fams = c.MEMBERS["m01"]; S = c.scans("nat"); K = [s["run"] for s in S]; per = {s["run"]: s["sub"] for s in S}; V, Y, row, X, D = {}, {}, {}, {}, c.OUT / "fit/nat"; D.mkdir(parents=True, exist_ok=True)
for s in S:
    k = s["run"]; f, v, y = c.read(s, fams)
    if not (D / f"{k}.npy").exists(): room(); np.save(D / f"{k}.npy", c.eeg_inputs(f, v, fams).astype(np.float32))
    V[k] = v; Y[k] = c.zs(y[c.FIRST:]); row[k] = c.rows(s, len(v), len(y)); X[k] = c.hold(c.heart_numbers(np.load(c.EV / f"heart/nat/{k}.npz")["t"], len(v)))
F = lambda k: np.load(D / f"{k}.npy").astype(np.float64)
print("features ready", round(time.time() - t0), "s", flush=True); B = c.lag_functions(); out, info = {}, []
for q, te in enumerate(a.folds("nat", [dict(sub=s["sub"], set="nat") for s in S])):
    room(); tr = [k for k in K if per[k] not in te]; tt = [k for k in K if per[k] in te]; n, mu, C = 0, 0.0, np.zeros((3029, 3029))
    for k in tr: e = F(k)[V[k]]; n += len(e); mu = mu + e.sum(0); C += e.T @ e
    mu = mu / n; C /= n; C -= np.outer(mu, mu); lam, U = c.eigsh(C, k=40, which="LA", tol=1e-9, v0=np.ones(len(C))); o = np.argsort(-lam); lam, U = lam[o], U[:, o]; del C
    G = {k: c.lagged(c.scale_run((F(k) - mu) @ U, lam) * np.sqrt(lam / lam[0]), row[k], B) for k in K}; var = c.heart_var([X[k] for k in tr]); H = {k: c.lagged(c.heart_z(X[k], var), row[k], B) for k in K}
    def run(Z, l): w, wo = c.fit_all({k: Z[k] for k in tr}, {k: Y[k] for k in tr}, {k: per[k] for k in tr}, l); return w, float(np.mean(list(c.per_person({k: c.corr(Z[k] @ wo[per[k]], Y[k]) for k in tr}, per).values())))
    R = {l: run(G, l) for l in c.LAMS}; l = max(R, key=lambda x: R[x][1]); Q = {}
    for h in c.HS: room(4); Q[h] = run({k: np.hstack([G[k], np.sqrt(h) * H[k]]) for k in K}, l)
    h = max(Q, key=lambda x: Q[x][1])
    for k in tt: out[f"eeg|nat:{k}"] = (G[k] @ R[l][0]).astype(np.float32); out[f"both|nat:{k}"] = (np.hstack([G[k], np.sqrt(h) * H[k]]) @ Q[h][0]).astype(np.float32)
    info.append(dict(fold=q, people=te, lam=l, h=h, inner=[R[l][1]] + [Q[x][1] for x in c.HS])); print(info[-1], round(time.time() - t0), "s", flush=True)
np.savez(c.OUT / "mine_nat_1.npz", **out); Yt, P = targets(["nat"]); r = {m: c.per_person({k.split("|")[1]: c.corr(out[k].astype(float), Yt[k.split("|")[1]]) for k in out if k.startswith(m + "|")}, P) for m in ("eeg", "both")}
g = summary([r["both"][p] - r["eeg"][p] for p in r["eeg"]]); (c.OUT / "mine_nat_1.json").write_text(json.dumps(dict(folds=info, people={p: [r["eeg"][p], r["both"][p]] for p in r["eeg"]}, gain=g), indent=1)); print("EEG", round(np.mean(list(r["eeg"].values())), 4), "with heart", round(np.mean(list(r["both"].values())), 4), g)
for k in K: os.remove(D / f"{k}.npy")
print("DONE", round(time.time() - t0), "s")
