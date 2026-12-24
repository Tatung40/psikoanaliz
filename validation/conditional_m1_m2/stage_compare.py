"""Align independently named charts and compare certificates, without rerunning them."""
import json,hashlib
from pathlib import Path
from stage_a import np,product,pairs
x=json.loads(Path('stage_py.json').read_text())
r={}
for line in Path('stage_r.txt').read_text().splitlines():
    k,*v=line.split()
    r[k]=list(map(float,v))
files=[open('stage_'+s+'.bin','rb') for s in ('py','r')]
stats={}
def check(name,n,perm=None):
    a,b=[np.fromfile(t,'<f8',2*n).reshape(2,-1) for t in files]
    if name=='P':b=b.reshape(2,64,64).transpose(0,2,1).reshape(2,-1)
    if perm is not None:
        b=b.reshape(2,len(perm),-1)[:,perm,:][:,:,perm].reshape(2,-1)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert (np.maximum(a[0],b[0])<=np.minimum(a[1],b[1])).all()
    count,err=stats.get(name,(0,0))
    stats[name]=count+n,max(err,float(abs(a.mean(0)-b.mean(0)).max()))
seen=set()
out={}
for K,L,n in product([3,4],range(6),[1000,8000]):
    for g in range(3):
        key=(K,g,1 if g<2 and L else L,n if g==2 and L in (2,4) else 1000)
        if key in seen:continue
        seen.add(key)
        check("P",4096)
    for G in pairs:
        tag=f'{K}-{L}-{n}-'+''.join(str(g+1) for g in G)
        if n!=1000 or L>1:continue
        for j,f in product([3,7],range(3)):
            id=f'{tag}-{j}-{f}'
            p,d,*py=x["rank"][id]
            assert r[id][:2]==[p,d]
            expect=([48,44,48] if len(G)==3 else [42,40,42])[f]+12*(K-3)
            assert p==expect and d==(len(G)-1)*(2 if f==0 else 1)
            R=np.array(r[id][2:]).reshape(5,4)
            assert R[:,0].min()>0 and R[:,2].max()<=1e8
            out[id]=dict(dim=[p,d],python=py,R=R.tolist())
            q=d+12*(K-2)
            cols=[]
            for i,h in product(range(1,13),[1,2]):
                free=i in (3,7) and (h==2 or f!=1)
                shift=i==j and (f==0 or h==3-f)
                cols.extend((i,h,t) for t in range(len(G) if free and not shift else 1))
            cols.extend((13,h,t) for t in range(1,len(G)) for h in [1,2])
            order=sorted(cols,key=lambda u:(u[2],u[0],u[1]))
            perm=list(range(q))+[q+order.index(c) for c in cols]
            assert len(perm)==p
            check('full',p*p,perm)
            check('phi_profile',q*q)
            check('efficient',d*d)
assert all(not f.read(1) for f in files)
U={k:[v,r[k][0]] for k,v in x['U'].items()}
assert all(0<=min(u)<=max(u)<.80 for u in U.values())
summary=dict(cost_Python=x['cost'],cost_R=r['cost'],cross=stats,
             max_U_gap=max(abs(a-b) for a,b in U.values()),
             null_max={k:max(max(v) for t,v in U.items() if t[0]==k and t[2] in '01') for k in '34'},
             max_condition=max(max(max(z[3] for z in i['python']),max(z[2] for z in i['R'])) for i in out.values()),
             min_efficient_lower=min(min(i['python'][-1][0],i['R'][-1][0]) for i in out.values()))
print(summary)
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
Path("stage_a_results.json").write_bytes((json.dumps(dict(summary=summary,U=U,ranks=out,
    binaries={f.name:digest(f.name) for f in files}),sort_keys=True,indent=None)+'\n').encode())
