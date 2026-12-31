import json,sys
for f in sys.argv[1:]:
    for d,x in json.load(open(f)).items():
        print(d, x["key"], x["scans"], "of", x["of"], "missing", x["missing"])
        for a,b in zip(x["picked_without"], x["picked_with"]): print("   without", a["picked"], "|", a["picked_nostate"], " with", b["picked"], "|", b["picked_nostate"], "inner", b["inner"])
