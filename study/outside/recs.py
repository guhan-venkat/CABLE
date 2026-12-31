"""The checkerboard recordings of NATVIEW: outside the scanner (out), inside with the scanner off (off), inside during fMRI (in).   python recs.py OUT.json      reads headers and markers only

Times are in samples of 5 kHz. s1: start marker of the stimulus; rest: starts of the five rest blocks (S 10); flick: starts of the five flicker blocks (S 25); end: S 99.
Rest comes first: 20 s of rest, 20 s of a 12 Hz checkerboard, five times (events.json of the data set)."""
import json, re, sys
from pathlib import Path
RAW, IN = Path("/data/outside/raw/raw_data"), Path("/data/raw/raw_data"); KIND = dict(out="checkerout", off="checkeroff"); INV = "/data/list/inventory.json"
def markers(p):
    t = open(str(p) + ".vmrk", encoding="utf-8", errors="replace").read(); M = [(re.sub(r"\s+", "", d), int(a) - 1, k) for k, d, a in re.findall(r"^Mk\d+=([^,]*),([^,]*),(\d+),", t, re.M)]; at = lambda c: [a for d, a, _ in M if d == c]
    return dict(s1=at("S1"), rest=at("S10"), flick=at("S25"), end=at("S99"), segments=sum(k == "New Segment" for *_, k in M), sync=sorted({d for d, _, k in M if k == "SyncStatus"}), started=(re.findall(r"New Segment,,\d+,\d+,\d+,(\d{14})", t) or [""])[0])
def header(p):
    h = open(str(p) + ".vhdr", encoding="utf-8", errors="replace").read(); imp = {a: b for a, b in re.findall(r"^(\S+):\s+(\d+|Out of Range!|\?+)\s*$", h[h.find("Impedance"):], re.M)}
    return dict(names=re.findall(r"^Ch\d+=([^,]+),,0\.5,", h, re.M), unit=sorted(set(re.findall(r"^Ch\d+=[^,]*,,([\d.]+),", h, re.M))), step=re.findall(r"SamplingInterval=([\d.]+)", h), imp=imp)
def recs():
    """one entry per recording: person, session, kind, path without ending, markers"""
    out = []
    for kind, task in KIND.items():
        for f in sorted(RAW.glob(f"sub-*/ses-*/eeg/*_task-{task}_eeg.set")):
            p = str(f)[:-4]; s, d = re.match(r"(sub-\d+)_(ses-\d+)", f.name).groups(); out.append(dict(rec=f"nat{s[4:]}-scan{int(d[4:])}-{kind}", person=f"nat{s[4:]}", ses=int(d[4:]), kind=kind, path=p, size=f.stat().st_size, **markers(p), **header(p)))
    return out
if __name__ == "__main__":
    R = recs(); json.dump(R, open(sys.argv[1], "w"), indent=0); fs = 5000
    print(len(R), "recordings", {k: sum(r["kind"] == k for r in R) for k in KIND}, "names patterns", len({tuple(r["names"]) for r in R}), "units", {tuple(r["unit"]) for r in R}, "steps", {tuple(r["step"]) for r in R})
    for r in R:
        n = r["size"] // (64 * 4); b = r["s1"][0] / fs if r["s1"] else None; print(r["rec"], r["started"], "S1", len(r["s1"]), "at", b, "rest", len(r["rest"]), [round((a - r["s1"][0]) / fs, 2) for a in r["rest"]] if r["s1"] else "", "flick", len(r["flick"]), [round((a - r["s1"][0]) / fs, 2) for a in r["flick"]] if r["s1"] else "", "end", [round((a - r["s1"][0]) / fs, 2) for a in r["end"]] if r["s1"] else r["end"], "after end", round(n / fs - (r["end"][-1] / fs if r["end"] else 0), 1), "segments", r["segments"], r["sync"], "imp>25:", [k for k, v in r["imp"].items() if v.isdigit() and int(v) > 25 or v.startswith("Out")])
