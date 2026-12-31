"""After the lock, exploratory: r with the real fMRI of another day in every one of the 64 regions.   python all_regions.py FITDIR OUT.csv
For each region the mean over people, the sign flip p, the p against the 1,000 models with a broken link, and the same p corrected for 64 regions (largest standardised value of each broken model over the regions).
Reference for every region: the person's own fMRI of the other day, and the mean fMRI course of the other people."""
import csv, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import scoring as S
L = [np.load(f) for f in sorted(Path(sys.argv[1]).glob("R_f?.npz"))]; names = [str(n) for n in L[0]["names"]][:64]; rec, run = [np.concatenate([z[k] for z in L]).astype(str) for k in ("pair_rec", "pair_run")]; R0, R = np.concatenate([z["r0"] for z in L])[:, :64], np.concatenate([z["r"] for z in L], 1)[:, :, :64]
T = {n: S.truth(n)[0][:, :64] for n in S.CHK}; ppl = sorted({S.person(n) for n in S.CHK}); mo = {p: S.zs(np.mean([np.mean([T[n] for n in S.CHK if S.person(n) == q], 0) for q in ppl if q != p], 0)) for p in ppl}; rows = {"region": names}
rows["other people's fMRI"] = np.mean([np.mean([S.corr(mo[p], T[n]) for n in S.CHK if S.person(n) == p], 0) for p in ppl], 0).round(3); D = S.by_person({(a, b): S.corr(T[a], T[b]) for a in S.CHK for b in S.CHK if S.person(a) == S.person(b) and a < b}); rows["day against day"] = np.mean(list(D.values()), 0).round(3)
def agg(x, keep): P = {}; [P.setdefault(S.person(r), []).append(i) for i, r in enumerate(rec) if keep(r)]; return P, np.mean([x[:, v].mean(1) for v in P.values()], 0)
for v in ("", "n"):
    for k in ("out", "off", "on"):
        keep = lambda r: S.kind(r) == k and S.version(r) == v; P, nu = agg(R, keep); _, ob = agg(R0[None], keep); ob = ob[0]; E = np.array([R0[x].mean(0) for x in P.values()]); m, s = nu.mean(0), nu.std(0); z, zn = np.abs((ob - m) / s), np.abs((nu - m) / s); mx = zn.max(1); n = f"{k}{' notch' if v else ''}"
        rows[f"r {n}"] = ob.round(3); rows[f"p sign flip {n}"] = [round(S.flips(E[:, j]), 4) for j in range(64)] if not v and k == "out" or v and k == "out" else [""] * 64; rows[f"p broken link {n}"] = ((1 + (zn >= z).sum(0)) / (1 + len(nu))).round(4); rows[f"p corrected {n}"] = np.array([(1 + (mx >= q).sum()) / (1 + len(mx)) for q in z]).round(4)
        o = np.argsort(-z); print(n, "regions with p < .05 against broken links:", int((rows[f"p broken link {n}"] < .05).sum()), "of 64 (3.2 expected by chance); corrected p < .05:", int((rows[f"p corrected {n}"] < .05).sum()), "| mean r over 64 regions", round(float(ob.mean()), 3), "p", round(float((1 + (np.abs(nu.mean(1)) >= abs(ob.mean())).sum()) / (1 + len(nu))), 4)); [print(f"      {names[i]:44s} r {ob[i]:+.3f}  broken link p {rows[f'p broken link {n}'][i]:.3f}  corrected {rows[f'p corrected {n}'][i]:.3f}   other people's fMRI {rows[chr(111)+'ther people'+chr(39)+'s fMRI'][i]:+.2f}") for i in o[:9]]
        print("      r over regions between this and the course of the other people:", round(float(np.corrcoef(ob, rows["other people's fMRI"])[0, 1]), 2))
with open(sys.argv[2], "w") as f: w = csv.writer(f); w.writerow(rows); w.writerows(zip(*rows.values()))
