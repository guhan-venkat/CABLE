"""The five folds of BOLDFlow (arXiv 2612.43488; github.com/Prot10/boldflow, commit 4ee332a0dfb2, boldflow/splits.py, seed 12345) for the 22 people of the NeuroBOLT data, in the format of confirm_splits.json.
    python folds5.py OLD_FOLDS NEW_FOLDS      writes NEW_FOLDS/confirm_splits.json with C1a replaced by the five folds
Rule: names sorted, shuffled with RandomState(12345); blocks of 4 test people, the last block takes the rest; the others shuffled by the same generator, the first 20% (rounded down) are validation people. The rule is that of subject_folds in BOLDFlow (MIT, notice in THIRD_PARTY.md)."""
import json, sys; from pathlib import Path
import numpy as np
old = json.loads((Path(sys.argv[1]) / "confirm_splits.json").read_text()); runs = sorted({n for s in old["C1a"] for n in s["test"]}); P = sorted({n.split("-scan")[0] for n in runs}); assert len(P) == 22 and len(runs) == 29
g = np.random.RandomState(12345); o = list(P); g.shuffle(o); size = len(o) // 5; f = lambda q: sorted(n for n in runs if n.split("-scan")[0] in q); out = []
for k in range(5):
    end = len(o) if k == 4 else (k + 1) * size; te = o[k * size:end]; rest = o[:k * size] + o[end:]; g.shuffle(rest); m = max(1, int(.2 * len(rest))); va = rest[:m]
    out.append(dict(name=f"bf{k + 1}", test=f(te), val=f(va), test_people=te)); print(f"fold {k + 1}: test {sorted(te)} ({len(f(te))} scans), validation {sorted(va)}, {len(rest) - m} training people")
assert sorted(n for s in out for n in s["test"]) == runs; d = Path(sys.argv[2]); d.mkdir(parents=True, exist_ok=True); (d / "confirm_splits.json").write_text(json.dumps(dict(old, C1a=out)))
inner = [dict(name=f"{s['name']}_{q}", test=f([q]), val=sorted(set(s["test"]) | set(s["val"])), test_people=[q]) for s in out for q in P if not set(f([q])) & (set(s["test"]) | set(s["val"]))]      # every training person predicted by the others of the same fold (key C1b); test and validation people of the fold stay out
(d / "inner").mkdir(exist_ok=True); (d / "inner/confirm_splits.json").write_text(json.dumps(dict(old, C1b=inner))); print(len(inner), "inner splits")
