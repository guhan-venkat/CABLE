"""Is the gain more than one wave shared by the whole brain? The global signal is taken out of the six other targets, and the predicted global signal out of the six other predictions, run by run."""
import numpy as np
from engine import *
Z = np.load("/data/rev/ens_and_targets.npz"); SIG = ["cuneus", "Heschl", "middle frontal", "precuneus", "putamen", "thalamus"]
def sp(x): x = x - x.mean(0); g = x[:, 6:]; return x[:, :6] - g * ((g * x[:, :6]).sum(0) / (g * g).sum())
def r6(p, y): return (p * y).sum(0) / np.sqrt((p * p).sum(0) * (y * y).sum(0) + 1e-30)
for d in (1, 0):
    v = {a: np.array([np.mean([r6(sp(Z[f"{a}|{r}"].astype(float)), sp(Z[f"target|{r}"].astype(float))) for r in day_of(q, d) if f"day|{r}" in Z.files], 0) for q in TESTED]) for a in ("pop", "day", "sham", "same")}
    print(f"day {d + 1}, global signal out: population {v['pop'].mean():.4f}, own other day {line((v['day'] - v['pop']).mean(1))}, another person's day {line((v['sham'] - v['pop']).mean(1))}, same day {line((v['same'] - v['pop']).mean(1))}"); print("    by signal (population, gain):", {s: (round(float(v['pop'][:, j].mean()), 3), round(float((v['day'] - v['pop'])[:, j].mean()), 3)) for j, s in enumerate(SIG)})
    s = np.array([np.mean([np.linalg.eigvalsh(np.corrcoef(Z[f"target|{r}"].T))[-1] / 7 for r in day_of(q, d)]) for q in TESTED]); t = np.array([np.mean([np.linalg.eigvalsh(np.corrcoef(Z[f"pop|{r}"].astype(float).T))[-1] / 7 for r in day_of(q, d) if f"day|{r}" in Z.files]) for q in TESTED]); print(f"    share of one common wave in the seven signals: fMRI {s.mean():.2f}, population prediction {t.mean():.2f}")
