"""Inventory of NATVIEW from headers only: volumes, triggers, clock, dates.   python -I inventory.py OUT.json"""
import re, json, gzip, struct, sys, glob, os, collections, datetime
import numpy as np
R="/data/raw/raw_data"; out=[]
def nii(p):
    with gzip.open(p,"rb") as f: h=f.read(352)
    dim=struct.unpack("<8h",h[40:56]); pix=struct.unpack("<8f",h[76:108]); dt=struct.unpack("<h",h[70:72])[0]; sl=struct.unpack("<2f",h[112:120]); return dim[1:5],[round(float(v),4) for v in pix[1:5]],dt,sl
for b in sorted(glob.glob(R+"/sub-*/ses-*/func/*_bold.nii.gz")):
    s,d,run=re.match(r".*/(sub-\d+)_(ses-\d+)_task-(.+)_bold\.nii\.gz",b).groups(); st=f"{s}_{d}_task-{run}"; e=f"{R}/{s}/{d}/eeg/{st}"
    dim,pix,dt,sl=nii(b); j=json.load(open(b.replace(".nii.gz",".json"))); r=dict(sub=s,ses=d,task=run,dim=dim,pix=pix,dtype=dt,tr=j["RepetitionTime"],nst=len(j["SliceTiming"]),st=j["SliceTiming"],te=j["EchoTime"])
    if os.path.exists(e+"_eeg.vmrk"):
        t=open(e+"_eeg.vmrk",encoding="utf-8",errors="replace").read(); M=re.findall(r"^Mk\d+=([^,]*),([^,]*),(\d+),\d+,\d+(?:,(\d+))?",t,re.M)
        p=np.array([int(q[2]) for q in M if q[1].strip()=="R128"])-1; seg=[q for q in M if q[0]=="New Segment"]; codes=collections.Counter(q[1].strip() for q in M); S={k:[int(q[2])-1 for q in M if re.sub(r"\s+","",q[1])==k] for k in ("S1","S99")}
        ej=json.load(open(e+"_eeg.json")); r.update(n_trig=len(p),first=int(p[0]) if len(p) else None,last=int(p[-1]) if len(p) else None,dt=dict(collections.Counter(np.diff(p).tolist()).most_common(6)),segs=[q[3] for q in seg],segpos=[int(q[2]) for q in seg],codes=dict(codes),s1=S["S1"],s99=S["S99"],dur=ej["RecordingDuration"],fs=ej["SamplingFrequency"],ref=ej["EEGReference"])
        h=open(e+"_eeg.vhdr",encoding="utf-8",errors="replace").read(); r["names"]=re.findall(r"^Ch\d+=([^,]+),",h,re.M); imp=re.findall(r"^(\S+):\s+(\d+|Out of Range!|\?+|\S+)\s*$",h[h.find("Impedance"):],re.M); r["imp"]={a:b for a,b in imp}
        r["filt"]=sorted(set(re.findall(r"µV\s+(\S+)\s+(\S+)\s+(\S+)",h)))
    out.append(r)
json.dump(out,open(sys.argv[1],"w"))
print(len(out),"runs with BOLD"); C=collections.Counter
print("dims",C((tuple(r["dim"][:3]),tuple(r["pix"]),r["dtype"]) for r in out)); print("TR",C(r["tr"] for r in out),"slices",C(r["nst"] for r in out),"slice timing patterns",len({tuple(np.round(r["st"],2)) for r in out}),"TE",C(r["te"] for r in out))
print("names patterns",len({tuple(r.get("names",[])) for r in out}),"filters",C(str(r.get("filt")) for r in out),"ref",C(r.get("ref") for r in out),"fs",C(r.get("fs") for r in out))
print("volumes by task",{t:sorted(C(r["dim"][3] for r in out if r["task"]==t).items()) for t in sorted({r["task"] for r in out})})
print("triggers minus volumes",sorted(C(r["n_trig"]-r["dim"][3] for r in out if "n_trig" in r).items()))
for r in out:
    if "n_trig" not in r: print("NO EEG",r["sub"],r["ses"],r["task"]); continue
    odd=r["n_trig"]!=r["dim"][3] or set(map(int,r["dt"]))-{10499,10500,10501} or len(r["segs"])!=1
    tail=r["dur"]*r["fs"]-(r["last"]+1) if r["last"] is not None else None
    if odd or tail is None or tail<10500: print("ODD",r["sub"],r["ses"],r["task"],"vol",r["dim"][3],"trig",r["n_trig"],"first",r["first"],"S1",r["s1"],"S99",r["s99"],"dt",r["dt"],"segs",r["segs"],r["segpos"],"samples after last trig",tail)
