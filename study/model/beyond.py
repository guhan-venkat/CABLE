"""What does CABLE know beyond a simpler prediction?    python beyond.py SET CABLE_DIR BASELINES_DIR [people: all|dev|held]
For every kind of baseline: its own r; the partial r of CABLE given the baseline's prediction (both residualised inside the scan, signal by signal); the partial r of the baseline given CABLE; the same with the baseline of
another person's scan as a check. Then, where head movement was recorded: r over still volumes only (FD below .2 mm for the volume and the 3 before it) and after FD and its three lags are regressed out of both sides."""
import sys; sys.path[:0] = [__import__("os").path.dirname(__import__("os").path.abspath(__file__))]
from score_personal import *
from baselines import body, lagged, FMRI2, FOLD, raw_name
def load(d, pre=""):
    P = {}
    for f in sorted(Path(d).glob("*.npz")):
        z = np.load(f)
        for k in z.files:
            if (pre and k.startswith(pre + "|")) or (not pre and "|" not in k): P[k.split("|")[-1]] = z[k].astype(float)
    return P
def res(u, B): B = np.c_[np.ones(len(u)), B]; return u - B @ np.linalg.lstsq(B, u, rcond=None)[0]
def partial(a, b, y): return np.mean([corr(res(a[:, [j]], b[:, [j]]), res(y[:, [j]], b[:, [j]]))[0] for j in range(y.shape[1])])
def people(d): o = {}; [o.setdefault(per[n], []).append(v) for n, v in d.items() if np.isfinite(v)]; return np.array([np.mean(o[u]) for u in sorted(o)])
def ci(v): h = tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return f"{v.mean():.3f} [{v.mean() - h:.3f}, {v.mean() + h:.3f}]  above zero {int((v > 0).sum())}/{len(v)}"
if __name__ == "__main__":
    set_, cd, bd = sys.argv[1:4]; who = sys.argv[4] if len(sys.argv) > 4 else "all"; runs = [r for r in runs_of(set_, ["cf2"]) if who == "all" or (r["sub"] in HELD) == (who == "held")]; Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs}; per = {r["run"]: r["sub"].replace("sleep_", "") for r in runs}; C = {n: p for n, p in load(cd, "ens").items() if n in Y}
    print(set_, who, len(C), "scans; CABLE r", ci(people({n: corr(p, Y[n]).mean() for n, p in C.items()})))
    for k in sorted(p.name for p in Path(bd).iterdir() if p.is_dir()):
        B = {n: p for n, p in load(Path(bd) / k).items() if n in C}; N = sorted(B)
        if not N: continue
        far = {n: next(m for m in N[N.index(n) + 1:] + N if per[m] != per[n]) for n in N}; cut = lambda x, n: np.resize(x, Y[n].shape) if len(x) < len(Y[n]) else x[:len(Y[n])]
        print(f"{k:10s} alone {ci(people({n: corr(B[n], Y[n]).mean() for n in N}))} | CABLE beyond it {ci(people({n: partial(C[n], B[n], Y[n]) for n in N}))} | it beyond CABLE {ci(people({n: partial(B[n], C[n], Y[n]) for n in N}))} | CABLE beyond another person's {people({n: partial(C[n], cut(B[far[n]], n), Y[n]) for n in N}).mean():.3f}")
    if runs[0]["set"] != "nb":
        still, reg, part = {}, {}, []
        for r in runs:
            n = r["run"]
            if n not in C: continue
            f = (Path(EV / "ucl/fmri") if r["set"] == "ucl" else FMRI2 / FOLD[r["set"]]) / f"{raw_name(r)}.npz"; fd = np.load(f, allow_pickle=True)["fd"]; L = np.stack([np.r_[np.zeros(k), fd[:len(fd) - k]] for k in range(4)], 1)[FIRST:FIRST + len(Y[n])]; q = L.max(1) < .2; part.append(q.mean()); reg[n] = corr(res(C[n], L), res(Y[n], L)).mean()
            if q.sum() >= 60: still[n] = corr(C[n][q], Y[n][q]).mean(); 
        both = people({n: corr(C[n], Y[n]).mean() for n in still}); print(f"head movement: still volumes {np.mean(part):.0%} | r on still volumes {ci(people(still))} (same scans, all volumes {both.mean():.3f}) | r after FD and its 3 lags are regressed out {ci(people(reg))}")
