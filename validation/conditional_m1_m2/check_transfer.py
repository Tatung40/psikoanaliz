"""Decode round-trip endpoints as exact dyadics. Never infer validity by overlap."""
import csv, hashlib, math, json
from pathlib import Path
from fractions import Fraction as F

def interval(a,b):
    l,h=map(F,map(float,(a,b)))
    assert l<=h
    return l,h

def consistent(v,w):
    assert max(v[0],w[0])<=min(v[1],w[1])

def radius(rows):
    x=sum(((b-a)/2)**2 for a,b in rows)
    r=math.nextafter(math.sqrt(float(x)),math.inf)
    assert F(r)**2>=x
    return r

def total(rows):
    return tuple(map(sum,zip(*rows)))

report={}
pairs=[]
for lang,old in [('py','python'),('r','r')]:
    src=Path('transfer_'+lang+'.csv')
    with src.open() as f:
        data={(int(k),int(i),int(j)):interval(l,h) for k,i,j,l,h in csv.reader(f)}
    pairs.append(data)
    with open(old+'_m1.csv') as f:
        prev={(r['key'],int(r['jet'])):interval(r['lo'],r['hi']) for r in csv.DictReader(f)}
    info={'sha256':hashlib.sha256(src.read_bytes()).hexdigest()}
    for k,face in [(3,1),(4,5)]:
        n=k*12+2
        ix=list(range(1,n+1))
        B=ix[1:-2:k]
        def H(i,j):
            return data[k,min(i,j),max(i,j)]
        p=data[k,0,0]
        assert 0<p[0] and p[1]-p[0]<=F(1,10**10)
        for index,agg in [(0,p),(4,total(data[k,i,0] for i in B)),
                          (5,total(H(i,j) for i in B for j in B))]:
            consistent(agg,prev[f'1_0_0_{face}_1',index])
        info[k]=dict(dim=n,p_width=float(p[1]-p[0]),
                     score_radius=radius(data[k,i,0] for i in ix),
                     information_radius=radius(H(i,j) for i in ix for j in ix))
    report[lang]=info

assert pairs[0].keys()==pairs[1].keys()
for key in pairs[0]:
    consistent(pairs[0][key],pairs[1][key])
report['entries']=len(pairs[0])
assert report['entries']==sum(1+n+n*(n+1)//2 for n in [38,50])
print(json.dumps(report,indent=2))
