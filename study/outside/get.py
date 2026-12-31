"""Download parts of the public NATVIEW bucket.   python get.py LISTING ROOT WORKERS REGEX [REGEX ...]
Files keep their path below ROOT. A file that is there with the listed size is not fetched again. Single-part files are checked against their MD5 (the ETag)."""
import sys, re, os, hashlib, urllib.request, urllib.parse, time, json
from concurrent.futures import ThreadPoolExecutor
B="https://fcp-indi.s3.amazonaws.com/"; P="data/Projects/NATVIEW_EEGFMRI/"; lst,root,w,*rx=sys.argv[1:]; rx=[re.compile(r) for r in rx]
R=[l.rstrip("\n").split("\t") for l in open(lst)]; T=[(k,int(s),e) for k,s,e,_ in R if any(r.search(k[len(P):]) for r in rx)]
def rng(k,a,b):
    for t in range(8):
        try:
            q=urllib.request.Request(B+urllib.parse.quote(k),headers={"Range":f"bytes={a}-{b}"})
            with urllib.request.urlopen(q,timeout=120) as r: x=r.read()
            assert len(x)==b-a+1; return x
        except Exception:
            if t==7: raise
            time.sleep(1+2*t)
def one(a):
    k,s,e=a; d=os.path.join(root,k[len(P):])
    if os.path.exists(d) and os.path.getsize(d)==s: return "have",s
    os.makedirs(os.path.dirname(d),exist_ok=True); tmp=d+f".part{os.getpid()}"; C=32<<20; h=hashlib.md5(); parts=[]
    with open(tmp,"wb") as f:
        for o in range(0,s,C): x=rng(k,o,min(s,o+C)-1); f.write(x); h.update(x)
    if "-" not in e and h.hexdigest()!=e: os.remove(tmp); return "MD5 "+k,0
    os.replace(tmp,d); return "ok",s
t=time.time(); n=0; b=0; bad=[]
with ThreadPoolExecutor(int(w)) as ex:
    for st,s in ex.map(one,T):
        n+=1; b+=s
        if st.startswith("MD5"): bad.append(st)
        if n%200==0: print(n,len(T),round(b/1e9,2),"GB",round(time.time()-t),"s",flush=True)
print("GET_DONE",len(T),"files",round(b/1e9,2),"GB",round(time.time()-t),"s; bad:",bad)
