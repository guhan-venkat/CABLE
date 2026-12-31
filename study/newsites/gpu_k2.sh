#!/bin/bash
# K2: the networks of H1 and H2 on a second unseen site, ds000116 (reference FCz). SIREN and SPaRCNet are trained again with the same people, seeds and settings (their weights had not been kept);
# UCL is predicted again beside it, to see that they are the models of H1 and H2. UnEBOLT: the weights of H1, only applied.
R=/data/newsites; ln -sfn /data/arr116f/c4 $R/arr/c4; mkdir -p $R/nets_k2/logs; cd $R/code
/data/env/bin/python - <<'PY'
import json; from pathlib import Path
d = json.load(open("/data/newsites/splits/nets.json")); odd = [f"odd:{f.stem}" for f in sorted(Path("/data/arr116f/c4").glob("*.npz"))]; assert len(odd) == 102
json.dump({f"new|k2{b}": dict(train=d[f"new|{h}"]["train"], val=d[f"new|{h}"]["val"], test=d[f"new|{h}"]["test"] + odd) for h, b in (("h1", "a"), ("h2", "b"))}, open("/data/newsites/splits/nets_k2.json", "w"), indent=1)
PY
/data/une/bin/python une_apply.py /data/out/une_ck/nbucl_h1_65_12345.pt $R/une/k2.npz ucl=$R/arr/ucl odd=/data/arr116f/c4 > $R/nets_k2/logs/une.log 2>&1; tail -n 1 $R/nets_k2/logs/une.log
for net in sparcnet siren; do
  /data/env/bin/python -W ignore nets.py --net $net --split $R/splits/nets_k2.json --name 'new|k2a,new|k2b' --out $R/nets_k2 --arr $R/arr > $R/nets_k2/logs/$net.log 2>&1 && echo "$net finished" &
done; wait; echo K2_NETS_DONE
