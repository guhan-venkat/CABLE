import json,statistics as st,math,sys
T={16:2.1199,21:2.0796,31:2.0395,38:2.0244,53:2.0057,70:1.9944,92:1.9861}
def ci(d):
    m=st.mean(d); h=T[len(d)-1]*st.stdev(d)/math.sqrt(len(d)); return f"{m:+.4f} [{m-h:+.4f}, {m+h:+.4f}] {sum(x>0 for x in d)}/{len(d)}"
def load(tag):
    B=json.load(open(f"results/equal_sizes/both_people{tag}.json")); N=json.load(open(f"results/equal_sizes/NAT{tag}.json")); O=json.load(open(f"results/equal_sizes/C4{tag}.json")); R={}
    for a in N: R[a]=dict(nb=B[a]["C1a"],rest=B[a]["C3"],nat=N[a]["C3"],odd=O[a]["C4"])
    return R
for tag in ("","_ng"):
    R=load(tag); print("\n=====",tag or "seven signals")
    G={"nb":["nb"],"rest":["rest"],"nat":["nat"],"odd":["odd"],"new 39":["nat","odd"],"71 outside development":["rest","nat","odd"],"all 93":["nb","rest","nat","odd"]}
    def arm(a,S): return [v for s in S for k,v in sorted(R[a][s].items())]
    own=("siren","sparcnet","morlet_mlp"); mp=("siren_m01","sparcnet_m01","maps_mlp")
    for g,S in G.items():
        for a in R: assert [k for s in S for k in sorted(R[a][s])]==[k for s in S for k in sorted(R["maps_est"][s])]
        A={a:arm(a,S) for a in R}; n=len(A["maps_est"]); mean=lambda ns:[sum(A[a][i] for a in ns)/len(ns) for i in range(n)]
        f=[x-y for x,y in zip(mean(mp),mean(own))]; m=[x-y for x,y in zip(A["maps_est"],mean(mp))]
        print(f"\n{g}"); print("  means", {a:round(st.mean(v),4) for a,v in A.items()})
        print("  features (3 networks)      ",ci(f)); print("  linear minus 3 networks    ",ci(m)); print("  features minus model (V6)  ",ci([x-y for x,y in zip(f,m)]))
        for a,b in zip(mp,own): print(f"    {b:11s} features {ci([x-y for x,y in zip(A[a],A[b])])}   linear minus it {ci([x-y for x,y in zip(A['maps_est'],A[a])])}")
        F=[(a+b-c-d)/2 for a,b,c,d in zip(A["maps_est"],A["maps_mlp"],A["morlet_est"],A["morlet_mlp"])]; M=[(a+c-b-d)/2 for a,b,c,d in zip(A["maps_est"],A["maps_mlp"],A["morlet_est"],A["morlet_mlp"])]; I=[a-b-c+d for a,b,c,d in zip(A["maps_est"],A["maps_mlp"],A["morlet_est"],A["morlet_mlp"])]
        print("  2x2: features",ci(F)," model",ci(M)," interaction",ci(I)," features-model",ci([x-y for x,y in zip(F,M)]))
