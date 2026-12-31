"""Do the people who gain with the EEG gain with the body model too?  Per person, day 2, day 1 and both."""
import numpy as np
from scipy.stats import spearmanr, pearsonr
from engine import *
from specific_body import B, Y, Z
g = lambda f, d: np.array([np.mean([f(i) for i in day_of(q, d) if i in B["pop"]]) for q in TESTED]); e = {d: g(lambda i: r7(Z[f"day|{i}"].astype(float), Y[i]) - r7(Z[f"pop|{i}"].astype(float), Y[i]), d) for d in (0, 1)}; b = {d: g(lambda i: r7(B["day"][i], Y[i]) - r7(B["pop"][i], Y[i]), d) for d in (0, 1)}
for n, x, y in (("day 2", e[1], b[1]), ("day 1", e[0], b[0]), ("both", e[0] + e[1], b[0] + b[1])): print(f"PEOPLE {n}: gain with the EEG against gain with pulse + belt + displacement, Pearson {pearsonr(x, y)[0]:+.2f} (p {pearsonr(x, y)[1]:.2f}), Spearman {spearmanr(x, y)[0]:+.2f} (p {spearmanr(x, y)[1]:.2f})")
print("PEOPLE EEG gain on day 2 against EEG gain on day 1, Spearman", round(float(spearmanr(e[1], e[0])[0]), 2)); print("PEOPLE", {q: (round(float(e[1][k]), 3), round(float(b[1][k]), 3)) for k, q in enumerate(TESTED)})
