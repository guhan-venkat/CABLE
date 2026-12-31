"""Part H1 to H3 of the protocol: who trains, who stops the networks, who is tested.   python splits.py LODO_RUN OUT
Run list and rule are those of ../lodo/lodo.py: every sixth person of every training set (third, ninth, ... in sorted order) only stops the networks.
OUT/nets.json      splits "new|h1" (NeuroBOLT -> UCL) and "new|h2" (NeuroBOLT + ds003768 rest -> UCL) for ../fair/nets.py, the set in front of every scan
OUT/une_h1.json    h1 for ../fair/gpu/une_run.py, no set in front: NeuroBOLT and UCL people have different numbers
OUT/ucl_cache.json all UCL scans, for `simple.py cache`
OUT/h3_{set}.json  the five splits of design lodo, "h3|set": SET left out"""
import json, os, sys; from pathlib import Path
sys.path[:0] = [os.environ.get("LODO", "/data/code/lodo"), os.environ.get("MODEL", "/data/code/model14"), os.environ.get("SWAP", "/data/code/swap")]
import lodo
run, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); I = lodo.Inputs(run, "maps", ["nb", "rest", "dg", "ucl", "nat"]); L = lodo.splits(I, "lodo")
def split(train_sets, test):
    P = {d: sorted({s for s in I.sub if s.startswith(d + ":")}) for d in train_sets}; stop = {p for d in train_sets for j, p in enumerate(P[d]) if j % 6 == 2}; tr = {p for v in P.values() for p in v} - stop
    pick = lambda who: [n for n, s in zip(I.name, I.sub) if s in who]; q = dict(train=pick(tr), val=pick(stop), test=[n for n in I.name if n.startswith(test + ":")])
    if test == "ucl": assert stop == {I.sub[i] for i in L["ucl"][1] if I.set[i] in train_sets}, "not the stopping people of lodo.py"
    return q
h1, h2 = split(["nb"], "ucl"), split(["nb", "rest"], "ucl"); bare = lambda q: {k: [n.split(":")[1] for n in v] for k, v in q.items()}
(out / "nets.json").write_text(json.dumps({"new|h1": h1, "new|h2": h2}, indent=1)); (out / "une_h1.json").write_text(json.dumps(bare(h1), indent=1))
u = bare(h1)["test"]; (out / "ucl_cache.json").write_text(json.dumps({"ucl|all": dict(train=u[:8], val=u[8:12], test=u[12:])}, indent=1))
for d, (tr, va, te) in L.items(): (out / f"h3_{d}.json").write_text(json.dumps({f"h3|{d}": {k: [I.name[i] for i in v] for k, v in (("train", tr), ("val", va), ("test", te))}}, indent=1))
people = lambda v: len({n.split("-scan")[0] for n in v})
for k, q in [("h1", h1), ("h2", h2)] + [(f"h3_{d}", {a: [I.name[i] for i in v] for a, v in zip(("train", "val", "test"), L[d])}) for d in L]: print(k, {a: f"{len(v)} runs of {people(v)} people" for a, v in q.items()}, "stop:", sorted({n.split("-scan")[0] for n in q["val"]}) if k in ("h1", "h2") else "")
