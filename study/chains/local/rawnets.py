import json,statistics as st,sys
T={16:2.131,17:2.120,22:2.080,32:2.040,71:1.994,93:1.986}
def ci(d): n=len(d); m=st.mean(d); h=T.get(n,1.99)*st.stdev(d)/n**.5; return f"{m:+.4f} [{m-h:+.4f}, {m+h:+.4f}] {sum(x>0 for x in d)}/{n}"
def f(j,m): R=j["r"][m]; return {u:sum(x)/len(x) for u,x in (R.items() if isinstance(R,dict) else zip(j["people"],R))}
pool={}
for s,a_,b_ in (("NeuroBOLT","arms_C1a","simple_neurobolt"),("Penn State","arms_C3","simple_ds003768"),("NATVIEW","arms_nat","simple_natview"),("oddball","arms_C4","simple_ds000116")):
    try: a,b=json.load(open(f"results/controls/{a_}.json")),json.load(open(f"results/controls/{b_}.json"))
    except FileNotFoundError: continue
    raw,own=f(a,"raw"),f(a,"own"); print(s,"raw",round(st.mean(raw.values()),4),"own",round(st.mean(own.values()),4),"own-raw",ci([own[u]-raw[u] for u in raw]))
    pool.setdefault("own-raw",[]).extend(own[u]-raw[u] for u in raw); pool.setdefault("own-level",[]).extend(own[u]-f(a,"level")[u] for u in raw); pool.setdefault("own-popw",[]).extend(own[u]-f(a,"popw")[u] for u in raw); pool.setdefault("own-fixed",[]).extend(own[u]-f(a,"fixed")[u] for u in raw)
    for m in ("mel2","siren","sparcnet","unebolt","loud"): v=f(b,m); d=[raw[u]-v[u] for u in raw]; print("   raw minus",m,ci(d)); pool.setdefault("raw-"+m,[]).extend(d); pool.setdefault("own-"+m,[]).extend(own[u]-v[u] for u in raw)
print("pooled"); [print("  ",k,ci(d)) for k,d in pool.items()]
