"""After the lock, exploratory.   python after5.py FITDIR OUT.json
1 how cleanly the prediction follows the flicker (r with the stimulus course, four driven regions and cuneus), outside against inside, same person and day, only days whose inside run passes the motion rule. No fMRI of the test person is involved, so its noise cannot hide a difference.
2 map over the 64 regions against the real one: group and person by person, with the p of the models with a broken link, and the same without the four driven regions"""
import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
FOUR = ["Occipital pole", "Inferior occipital gyrus", "Calcarine cortex posterior", "Descending occipital gyrus"]; N = [np.load(f) for f in sorted(Path(sys.argv[1]).glob("N_f?.npz"))]; names = [str(n) for n in N[0]["names"]]; ix = [names.index(n) for n in FOUR]; cu = S.seven(names)[0]; o = {}; f = lambda q: f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] p {q['p']:.4f} above {q['above']}/{q['n']}" if isinstance(q, dict) and "lo" in q else q
PP = {str(r): z["P"][i].astype(float) for z in N for i, r in enumerate(z["test"])}; Z = {str(r): (z["size0"][i][:64], z["size"][:, i, :64]) for z in N for i, r in enumerate(z["test"])}; T = {n: S.truth(n)[0] for n in S.CHK}; mean = lambda D: {p: np.mean(v, 0) for p, v in D.items()}
for v in ("", "n"):
    c = {}
    for r in PP:
        if S.version(r) == v and f"{S.person(r)}-scan{S.session(r)}-checker" in S.CHK: st = S.stim(S.person(r))[:, None]; x = S.corr(PP[r], np.repeat(st, PP[r].shape[1], 1)); c[S.person(r), S.session(r), S.kind(r)] = np.r_[x[ix].mean(), -x[cu]]
    for j, reg in enumerate(("four regions", "cuneus (sign turned)")):
        for a, b in (("out", "on"), ("out", "off"), ("off", "on")):
            d = {}; [d.setdefault(p, []).append((c[p, s, a][j], c[p, s, b][j])) for p, s, k in c if k == a and (p, s, b) in c]; m = mean(d); o[f"{'notch' if v else 'plain'} follows the flicker, {reg}, {a} against {b}"] = dict(a=S.group([x[0] for x in m.values()]), b=S.group([x[1] for x in m.values()]), difference=S.group([x[0] - x[1] for x in m.values()]))
RM = {n: (T[n][:, :64] * S.stim(S.person(n))[:, None]).mean(0) for n in S.CHK}; rr = lambda x, y: float(np.corrcoef(x, y)[0, 1]); rest = [i for i in range(64) if i not in ix]
for v in ("", "n"):
    for k in ("out", "off", "on"):
        Q = [(r, n) for r in sorted(PP) if S.kind(r) == k and S.version(r) == v for n in S.truth_of(r)]; P = {}; [P.setdefault(S.person(r), []).append((RM[n], Z[r][0], Z[r][1])) for r, n in Q]; R, M, H = (np.array([np.mean([x[i] for x in q], 0) for q in P.values()]) for i in range(3))
        for lab, sel in (("64 regions", list(range(64))), ("60 regions, without the four", rest)):
            ob = rr(R.mean(0)[sel], M.mean(0)[sel]); g = H.mean(0)[:, sel]; nu = np.array([rr(R.mean(0)[sel], x) for x in g]); e = [rr(a[sel], b[sel]) for a, b in zip(R, M)]; ne = np.mean([[rr(a[sel], y) for y in h[:, sel]] for a, h in zip(R, H)], 0)
            o[f"map {'notch' if v else 'plain'} {k}, {lab}"] = dict(r_group=round(ob, 3), p_broken_link=round(float((1 + (np.abs(nu) >= abs(ob)).sum()) / (1 + len(nu))), 4), person_by_person=S.group(e), p_broken_link_person=round(float((1 + (np.abs(ne) >= abs(np.mean(e))).sum()) / (1 + len(ne))), 4))
json.dump(o, open(sys.argv[2], "w"), indent=1); [print(n, "|", {a: f(b) for a, b in w.items()}) for n, w in o.items()]
