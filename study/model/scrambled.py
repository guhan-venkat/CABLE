"""What a model scores by chance: its prediction for one scan against the measured fMRI of the scans of all other people (cut to the shorter one), scans averaged inside the person whose EEG was read, people as units.
python scrambled.py SET OUT.json NAME=KIND:PATH ...      kinds as in versus.py"""
from versus import *
if __name__ == "__main__":
    set_, out = sys.argv[1:3]; Y = {r["run"]: r["Ynb"][FIRST:].astype(float) for r in runs_of(set_, ["cf2"])}; J = dict(set=set_, r={}, own={})
    ci = lambda d: tdist.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    for a in sys.argv[3:]:
        name, k = a.split("=", 1); d, o = {}, {}
        for (s, n), p in read(k, Y).items():
            q = [corr(p[:min(len(p), len(y))], y[:min(len(p), len(y))]).mean() for m, y in Y.items() if person(m) != person(n)]; d.setdefault(person(n), []).append(np.mean(q)); o.setdefault(person(n), []).append(corr(p, Y[n]).mean())
        v, w = [np.array([np.mean(x[u]) for u in sorted(x)]) for x in (d, o)]; J["r"][name], J["own"][name], J["people"] = v.tolist(), w.tolist(), sorted(d); print(f"{set_} {name}: own scan {w.mean():.4f}, scans of other people {v.mean():+.4f} [{v.mean() - ci(v):+.4f}, {v.mean() + ci(v):+.4f}], above zero in {(v > 0).sum()}/{len(v)}, p {flip(v):.4f}", flush=True)
    json.dump(J, open(out, "w"))
