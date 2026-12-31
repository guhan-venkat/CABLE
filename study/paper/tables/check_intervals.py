"""Looks up every "value (lower to upper)" of the manuscript in the stored results and lists those without a match.

A value counts as found when a stored mean and its interval round to the printed digits (half up, either sign).
"""
import json,re,os,glob
from decimal import Decimal,ROUND_HALF_UP
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','')
T=[]
def walk(o,k=''):
    if isinstance(o,dict):
        lo=o.get('lo',o.get('low')); hi=o.get('hi',o.get('high')); m=o.get('mean',o.get('value',o.get('share',o.get('slope',o.get('diff')))))
        if isinstance(lo,(int,float)) and isinstance(hi,(int,float)) and isinstance(m,(int,float)): T.append((m,lo,hi,k))
        for a,b in o.items(): walk(b,k+'/'+str(a))
    elif isinstance(o,list):
        if len(o) in (3,5) and all(isinstance(x,(int,float)) for x in o): T.append((*o[:3],k))
        if len(o)==2 and isinstance(o[1],list) and len(o[1])==2 and all(isinstance(x,(int,float)) for x in [o[0],*o[1]]): T.append((o[0],*o[1],k))
        for i,b in enumerate(o): walk(b,k+f'[{i}]')
    elif isinstance(o,str):
        m=re.findall(r'([+-−]?\d*\.\d+)%? ?[\[(]([+-−]?\d*\.\d+)(?:,| to) ?([+-−]?\d*\.\d+)[\])]',o)
        for x in m:
            try: T.append((*[float(y.replace('−','-')) for y in x],k))
            except: pass
walk(json.load(open(R+'results/numbers.json')))
for f in glob.glob(R+'outside/results/*.json'): walk(json.load(open(f)),os.path.basename(f))
print(len(T),'stored triples')
def rd(x,d): return Decimal(repr(x)).quantize(Decimal(1).scaleb(-d),ROUND_HALF_UP)
def ok(a,b,c,da,db,dc,s=1):
    for m,l,h,k in T:
        for q in ((m*s,l*s,h*s),(-m*s,-h*s,-l*s),(m*s,h*s,l*s)):
            if rd(q[0],da)==a and rd(q[1],db)==b and rd(q[2],dc)==c: return k
HAND={('-0.011','-0.037','0.014'):'PROTOCOL.md, entry 29 (gaps of 20 volumes, UCL, 16 people)',
      ('0.008','-0.001','0.017'):'PROTOCOL.md, entry 108 (first three minutes, 92 people)',
      ('0.044','0.022','0.066'):'experiments/bridge009/results/confirm_summary.json, C3, ours_native minus mel_mlp_native per person, t interval',
      ('0.031','-0.051','0.114'):'results/questions/stages_ds003768.json, sleep, asleep minus W',
      ('0.166','0.115','0.217'):'results/questions/moved_natview.json, gaps of 20 volumes, .2 to .5 mm, EEG over the fMRI alone, people who have still volumes too',
      ('0.192','0.153','0.231'):'results/questions/moved_ds003768.json, the same',
      ('0.116','0.058','0.174'):'results/questions/moved_ds000116.json, the same',
      ('0.63','0.32','0.84'):"results/questions/stages_ds003768.json, rest, share of the regions' variance in the global signal",
      ('0.63','0.33','0.82'):'results/questions/stages_ds003768.json, sleep, the same (.6349)',
      ('-0.009','-0.052','0.033'):'outside/REVIEW.md and outside/review/logs/r09.log, outside, CABLE minus eye signals only',
      ('-0.005','-0.044','0.033'):'outside/REPORT.md and outside/results/regions_chk.json, plain out minus on, four regions, 15 people',
      ('0.006','-0.078','0.090'):'outside/results/results.json, differences, out_minus_on, cuneus, 15 people',
      ('0.0047','0.0022','0.0072'):'results/scrambled_natview.json, cable, t interval over 22 people',
      ('0.0045','0.0026','0.0063'):'results/scrambled_ds000116.json, cable, t interval over 17 people',
      ('0.018','-0.006','0.042'):'experiments/bridge009/results/c4_summary.json, the same difference'}                  # traced by hand
hand=[]
bad=[]; n=0
for f in ['abstract','introduction','results','discussion','appendix','methods']:
    s=open(R+'paper/sections/'+f+'.tex').read().replace('$-$','-').replace('$','')
    for m in re.finditer(r'(-?\d+(?:\.\d+)?)(\\%)?\s*(?:ahead|behind|below)?,?\s*\((?:95\\% interval )?(-?\d+(?:\.\d+)?)(?:\\%)? to (-?\d+(?:\.\d+)?)|(-?\d+\.\d+)(?: ahead| behind)?, (-?\d+\.\d+) to (-?\d+\.\d+)',s):
        g=m.groups(); v=g[0],g[2],g[3]; pct=bool(g[1])
        if g[0] is None: v=g[4],g[5],g[6]
        d=[len(x.split('.')[1]) if '.' in x else 0 for x in v]; n+=1
        a=[Decimal(x) for x in v]; k=ok(*a,*d)
        if not k and pct: k=ok(*[x/100 for x in a],*[e+2 for e in d]) or ok(*[1-a[0]/100,1-a[2]/100,1-a[1]/100],*[e+2 for e in d])
        if not k and v in HAND: hand.append((f,v,HAND[v])); continue
        if not k: bad.append((f,s[max(0,m.start()-60):m.end()+3].replace('\n',' ')))
print(n,'triples in the text,',len(hand),'traced by hand,',len(bad),'without a source')
for h in hand: print('  by hand:',h)
for b in bad: print(b)

