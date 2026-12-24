"""Stage A only. Continuous probability and Fisher enclosures. No draws."""
from fisher import *
from itertools import product
from pathlib import Path
from python_audit import cost

def table(K,g,law,n):
    mu=[0,-.5,.5][g]
    v=I([10,12,9][g])/10
    co=[]
    for i,(a,b) in enumerate(zip([85,125,110,140,90,105,120,80,130,100,150,95],
                                [-16,-12,-4,-8,-1,1,4,7,10,13,16,-6]),1):
        a,b=I(a)/100,I(b)/10
        if g==2 and i==3 and law>=2:
            root=I(1) if n==1000 else I(down(np.sqrt(.125)),up(np.sqrt(.125)))
            h=3*I(1)/5 if law%2 else 2*root/5
            if law<4:b=b+h
            else:a=a+h
        co.append((a,b,I(0 if law and i in (1,3,7) else 12)/100,
                   I(100 if K==3 or law and i in (2,3,8) else 92)/100))
    z=I(np.arange(-288,289))/24
    half=(-z*z/4).exp()
    w=half*half*I(.3989422804014326,.3989422804014328)/24
    theta=v*z+mu
    def block(offset):
        # Paired response products and leave-one-out derivatives
        slots=[];ders=[]
        for i in range(6):
            a,b,c,u=co[offset+i]
            r=theta-b
            L=1/(1+(-a*r).exp());F=1/(1+(a*r).exp())
            d=(u-c)*L*F
            bit=(np.arange(64)>>i)&1
            slots.append(at(stack([(1-c)*F+(1-u)*L,c*F+u*L]),bit))
            ders.append([t*(2*bit[:,None]-1) for t in [d*r,-d*a,F,-L][:K]])
        def prod(skip):
            x=I(1)
            for i,f in enumerate(slots):
                if i!=skip:x=x*f
            return x
        jets=[]
        for i in range(6):
            rem=prod(i)
            jets.extend(rem*t for t in ders[i])
        return prod(-1),jets
    A,U=block(0);B,V=block(6)
    def integ(x,y):
        r=mm(x*w,tr(y))+sym(2.**-58)
        return I(r.l.ravel(),r.h.ravel())
    P=integ(A,B)
    if law>=2:return P,None
    D=stack([integ(x,B) for x in U]+[integ(A,x) for x in V]+
            [integ(A*z/v,B),integ(A*(z*z-1)/v,B)])
    assert len(P.l)==4096 and P.l.min()>0
    mass=P.sum()
    total=mm(D,I(np.ones((4096,1))))
    assert mass.l<=1<=mass.h and (total.l<=0).all() and (total.h>=0).all()
    u=mm(D/P,tr(D))

    return P,u

def chartA(K,groups,item,f):
    # physical local derivative map, column order shifts, g/1-u, levels, focal location/SD
    tested=[0,1] if f==0 else [f%2]
    G=len(groups)
    d=len(tested)*(G-1)
    m=12*(K-2)
    p=24+2*(G-1)+(G-1)*(4 if f!=1 else 2)+m
    rows=[]
    s=I([10,12,9][groups[0]])/10
    for r in range(G):
        M=np.zeros((12*K+2,p));j=d+m
        for t in range(12):
            for h in (0,1):
                free=t in (2,6) and (f!=1 or h==1)
                shift=t==item and h in tested
                M[t*K+h,j+(r if free and not shift else 0)]=1
                if r and shift:M[t*K+h,(r-1)*len(tested)+tested.index(h)]=1
                j+=G if free and not shift else 1
            for h in range(K-2):M[t*K+2+h,d+t*(K-2)+h]=1
        assert j==p-2*(G-1)
        if r:M[-2:,j+2*r-2:j+2*r]=np.eye(2)
        weights=stack(([1/s,s]+[I(1)]*(K-2))*12+[s,s])
        rows.append(I(M)*at(weights,np.s_[:,None]))
    return rows,d,m

def schur(A,k):
    B=at(A,np.s_[:k,k:]); C=at(A,np.s_[k:,k:])
    ci=audit(C)
    W=np.linalg.solve(mid(C),mid(B).T).T
    T=I(np.c_[np.eye(k),-W])
    E=I(ab(mm(I(W),C)-B).ravel())
    err=((E*E).sum()/ci[0]).h
    S=mm(mm(T,A),tr(T))+sym(err)
    return S,[ci,audit(S)]

def pool(P,s,k):
    x=I(P.l.reshape(4,16,64),P.h.reshape(4,16,64))
    z=[at(x,np.s_[j,:,:]) for j in range(4)]
    e=(-sum(z)*s).exp()
    # coefficients <=k via balanced tree of truncated generating polynomials
    total=I(0)
    for j in [1,2]:
        t=z[j]*s*e
        t=I(t.l.ravel(),t.h.ravel())
        v=[1-t,t]
        while len(v[0].l)>1:
            v=[sum(at(v[i],slice(None,None,2))*at(v[l-i],slice(1,None,2))
                   for i in range(len(v)) if 0<=l-i<len(v))
               for l in range(min(k+1,2*len(v)-1))]
        total+=sum(v)
    prob=I(1);step=I(-1).exp()*s
    for i in range(1,s+1):prob=prob*(step/i)
    return float(min(1,(total/prob).h.item()))

pairs=[[0,1,2],[0,1],[0,2],[1,2]]
def compute():
    rank={};bounds={};cache={}
    with open('stage_py.bin','wb') as out:
        def save(a):np.stack([a.l,a.h]).astype('<f8').tofile(out)
        for K,law,n in product([3,4],range(6),[1000,8000]):
            s={1000:100,8000:400}[n]
            vals=[]
            for g in range(3):
                key=(K,g,1 if g<2 and law else law,n if g==2 and law in (2,4) else 1000)
                if key not in cache:
                    cache[key]=table(key[0],g,key[2],key[3]);save(cache[key][0])
                vals.append(cache[key])
            small={}
            for groups in pairs:
                k=((s*len(groups)).bit_length()-1)//2
                ub=I(1)
                for g in groups:
                    if (g,k) not in small:small[g,k]=pool(vals[g][0],s,k)
                    ub*=small[g,k]
                tag=f'{K}-{law}-{n}-'+''.join(str(g+1) for g in groups)
                bounds[tag]=min(1,float(ub.h))
                if n!=1000 or law>1:continue
                for item,f in product([2,6],range(3)):
                    maps,d,m=chartA(K,groups,item,f)
                    F=sum(mm(tr(M),mm(vals[g][1],M)) for M,g in zip(maps,groups))/len(groups)
                    full=audit(F)
                    S,p=schur(F,d+m);E,q=schur(F,d)
                    for arr in (F,S,E):save(arr)
                    rank[f'{tag}-{item+1}-{f}']=[len(F.l),d,full,*p,*q]
    assert len(rank)==len(bounds)==96
    return dict(rank=rank,U=bounds,cost=cost())
if __name__=='__main__':
    x=compute()
    Path('stage_py.json').write_text(json.dumps(x,indent=1)+'\n')
    print(x["cost"],max(x["U"].values()))
