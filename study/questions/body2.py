import json,statistics as st,math
Tq={13:2.1604,15:2.1314,16:2.1199,20:2.0860,21:2.0796,31:2.0395,91:1.9864,32:2.0369,69:1.9949,70:1.9944}
def ci(d,short=False):
    m=st.mean(d); h=Tq[len(d)-1]*st.stdev(d)/math.sqrt(len(d)); return f"{m:+.3f} [{m-h:+.3f}, {m+h:+.3f}] {sum(x>0 for x in d)}/{len(d)}"
D={k:json.load(open(f"results/body2/{k}.json")) for k in ("nb","c3","nat","c4","h1","k2a")}
def val(k,tag,m):
    c=6 if ("g1" in tag or "g7" in tag) else 7; r=D[k]["r"][tag][m]; return {q:st.mean(v[:c]) for q,v in r.items()}
nets=("siren","sparcnet","mel2","unebolt")
import sys
rows=["as measured","other|heart","heart","other|body","body","semi|body","g7","body+g7","semi|body+g7","smooth"]
for k in D:
    print("\n==",k,len(val(k,"body","cable")),"people; columns",{t:D[k]["regressors"][t] for t in ("heart","body","body+g7")})
    ms=[m for m in ("cable","one","siren","sparcnet","mel2","unebolt","ens","heart","all","curve","raw","level","popw","maps_est","maps_mlp","morlet_est","morlet_mlp") if m in D[k]["r"]["body"]]
    print(f"{'':16s}"+" ".join(f"{m[:8]:>8s}" for m in ms))
    for t in rows: print(f"{t:16s}"+" ".join(f"{st.mean(val(k,t,m).values()):8.3f}" for m in ms))
best={k:max(nets,key=lambda m:st.mean(val(k,"as measured",m).values())) for k in D}; print("\nbest network",best)
S4=("nb","c3","nat","c4")
def lead(t,m=None,a="cable",S=S4):
    out=[]
    for k in S:
        x=val(k,t,a); y=val(k,t,m or best[k]); out+=[x[q]-y[q] for q in sorted(x)]
    return out
for a,m,name in (("cable",None,"CABLE minus best network"),("one",None,"single linear minus best network"),("cable","ens","CABLE minus average of networks"),("cable","siren","CABLE minus SIREN"),("cable","mel2","CABLE minus MEL"),("cable","heart","CABLE minus trained heart"),("cable","curve","CABLE minus curve"),("cable","all","CABLE minus all body signals")):
    print("\n"+name)
    for t in rows:
        if m=="all": print(f"  {t:14s} four sets {ci(lead(t,m,a))}  "+"  ".join(f"{k} {ci(lead(t,m,a,(k,)))}" for k in S4)); continue
        print(f"  {t:14s} four sets {ci(lead(t,m,a))}  "+"  ".join(f"{k} {ci(lead(t,m,a,(k,)))}" for k in D)+f" | new sites {ci(lead(t,m,a,('h1','k2a')))}")
print("\ngrowth of the lead over the best network beyond another person's regressors")
for S in (S4,)+tuple((k,) for k in D): 
    for t in ("body","heart"): print("  ",S,t,ci([x-y for x,y in zip(lead(t,S=S),lead("other|"+t,S=S))]))
print("\n2x2 after removal")
for t in ("as measured","body","g7","body+g7"):
    for S in (S4,)+tuple((k,) for k in S4):
        F,M=[],[]
        for k in S:
            v={m:val(k,t,m) for m in ("maps_est","maps_mlp","morlet_est","morlet_mlp")}
            for q in sorted(v["maps_est"]): a,b,c,d=(v[m][q] for m in ("maps_est","maps_mlp","morlet_est","morlet_mlp")); F.append((a+b-c-d)/2); M.append((a+c-b-d)/2)
        print(f"  {t:12s} {str(S):28s} features {ci(F)}  model {ci(M)}")
print("\nby signal, CABLE, body+g7 and body")
sig=D["nb"]["signals"]; print(sig)
for k in D:
    for t in ("as measured","body","g7","body+g7"): r=D[k]["r"][t]["cable"]; print(f"  {k:4s} {t:12s}"," ".join(f"{st.mean(v[j] for v in r.values()):6.3f}" for j in range(7)))
