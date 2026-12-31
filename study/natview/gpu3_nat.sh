#!/bin/bash
# gpu3: two streams bring NATVIEW's arrays (first half to /data/arrN/nat, second half to /data/in3). When every run is there in full, link them together, then the folds
/data/env/bin/python - <<'X' || /data/une/bin/python - <<'Y'
raise SystemExit(1)
X
import json, os, time, zipfile
def good(p):
    try: return bool(zipfile.ZipFile(p).namelist())
    except Exception: return False
while not os.path.exists("/data/in3/natm/folds/splits.json"): time.sleep(5)
want = {n for v in json.load(open("/data/in3/natm/folds/splits.json")).values() for p in v.values() for n in p}; ok = {}; os.makedirs("/data/arrN/nat_all", exist_ok=True)
while len(ok) < len(want):
    for n in want - set(ok):
        for d in ("/data/in3/arrN/nat", "/data/arrN/nat"):
            if good(f"{d}/{n}.npz"): ok[n] = f"{d}/{n}.npz"; break
    print(time.strftime("%H:%M"), len(ok), "of", len(want), flush=True); time.sleep(10)
for n, p in ok.items():
    q = f"/data/arrN/nat_all/{n}.npz"
    if not os.path.exists(q): os.link(p, q)
os.path.lexists("/data/arr/nat") and os.remove("/data/arr/nat"); os.symlink("/data/arrN/nat_all", "/data/arr/nat"); os.path.exists("/data/natm") or os.symlink("/data/in3/natm", "/data/natm"); print("READY", flush=True)
Y
bash /data/code/natview/gpu_nat.sh $1 nat_03 nat_07
