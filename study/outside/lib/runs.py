"""The list of NATVIEW runs used here, made from the headers (inventory.py -> inventory.json).

Run names are natPP-scanS-TASK: person PP, session number S, task (films: name and showing, e.g. dme-1).
stim() is the film or stimulus: two showings of one film have the same one. Rest has none (nothing is time-locked)."""
import json, os, re
INV = os.environ.get("NAT_INV", "/data/list/inventory.json"); RAW = "/data/raw/raw_data"
def name(r): return f"nat{r['sub'][4:]}-scan{int(r['ses'][4:])}-" + re.sub(r"_run-0?(\d+)", r"-\1", r["task"])
def path(r, kind): return f"{RAW}/{r['sub']}/{r['ses']}/{'func' if kind == 'bold' else 'eeg'}/{r['sub']}_{r['ses']}_task-{r['task']}_{kind}"
def runs(peer=False):
    R = [dict(r, run=name(r)) for r in json.load(open(INV))]; return [r for r in R if peer or r["task"] != "peer"]
def person(run): return run.split("-scan")[0]
def session(run): return int(re.search(r"-scan(\d)", run).group(1))
def task(run): return run.split("-", 2)[2]
def stim(run): return re.sub(r"-\d$", "", task(run))
_T = {}
def start(run):
    """when the recording of a run started (first marker of the raw EEG file), for the order inside a day"""
    if not _T: _T.update({r["run"]: r["segs"][0] for r in runs(True) if r.get("segs")})
    return _T[run]
