"""Real fMRI only, no prediction: size of the response to the flicker in every signal, the table behind the choice of the four visual regions (ADDENDUM_outside.md).   python real_response.py OUT.csv
size: slope of the signal (mean 0, SD 1 over volumes 12 to 97) on the stimulus course, averaged over the days of a person; t over 21 people."""
import csv, sys; sys.dont_write_bytecode = True
import numpy as np
import scoring as S
names = S.truth(S.CHK[0])[1]; d = {}
for n in S.CHK: d.setdefault(S.person(n), []).append((S.truth(n)[0] * S.stim(S.person(n))[:, None]).mean(0))
M = np.array([np.mean(v, 0) for v in d.values()]); t = M.mean(0) / (M.std(0, ddof=1) / np.sqrt(len(M)))
with open(sys.argv[1], "w") as f:
    w = csv.writer(f); w.writerow(["signal", "size", "t", "people with a rise", "people"]); [w.writerow([names[i], round(float(M[:, i].mean()), 4), round(float(t[i]), 2), int((M[:, i] > 0).sum()), len(M)]) for i in np.argsort(-np.abs(t))]
print("signals", len(names), "people", len(M), "| |t| above 5.4:", [(names[i], round(float(t[i]), 1)) for i in np.argsort(-np.abs(t)) if abs(t[i]) > 5.4])
