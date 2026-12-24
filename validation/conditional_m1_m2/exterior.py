"""Exterior KL tests and directional complex majorants. No perturbed response fit."""
from loc import *
from fractions import Fraction
def alphabet(mu,sd,co):
    z=I(np.arange(-288,289))/24
    x=mu+sd*z
    w=(-z*z/4).exp()
    w=w*w*I(.3989422804014326,.3989422804014328)/24
    def table(offset):
        p=I(1)
        for j in range(6):
            a,b,c,u=map(I,co[j+offset])
            l=1/(1+(-a*(x-b)).exp());f=1/(1+(a*(x-b)).exp())
            p=p*at(stack([(1-c)*f+(1-u)*l,c*f+u*l]),(np.arange(64)>>j)&1)
        return p
    t=dot(table(6)*w,tr(table(0)))+sym(2.**-76)
    return I(t.l.ravel(),t.h.ravel())

def analytic(row,g,k,M,T,zproof):
    (mu,v),co,obs=unpack(row,g)
    sd=I(down(np.sqrt(v)),up(np.sqrt(v)))
    P=alphabet(mu,sd,co)
    counts=obs[:,0];bits=obs[:,1:].astype(int);ix=bits@(1<<np.arange(12))
    assert len(set(ix))==len(counts) and P.l.min()>0
    hist=np.zeros(4096);hist[ix]=counts
    gaps=[]
    for j in range(12):
        other=ix^(1<<j)
        a=logI(I(counts)/(counts+hist[other]))
        b=logI(at(P,ix)/(at(P,ix)+at(P,other)))
        gaps.append(red((a-b)*counts).pair())
    # Uniform over complex t of modulus <=10 and directional perturbation 1e-7.
    G=M@chart(k,g).T
    axes=zproof['axes']
    scale=norm(T)
    width=mask(G.T,I(abs(zproof['h']))*10+axes+I(scale)*1e-7).h
    assert max(width)<.02 and np.min(co[:,0])>.19 and max(width[-2:])<.001
    # Bound changes on bins using interval products. Outside |z|<=12 use tails.
    bins=np.arange(-768,769)/64
    z=I(bins[:-1],bins[1:])
    theta=sd*z+mu
    dtheta=I(width[-2])+I(width[-1])*ab(z)
    W=((-z*z)/4).exp()
    mass=W*W*I(.3989422804014326,.3989422804014328)/64
    base=I(1);diff=I(0)
    for j in range(12):
        a,b,c,u=map(I,co[j])
        da,db,dc=width[k*j:k*j+3]
        du=width[k*j+3] if k==4 else 0.
        r=theta-b
        L=1/(1+(-a*r).exp());F=1/(1+(a*r).exp())
        deta=I(da)*ab(r)+(a+da)*(dtheta+db)
        q=deta.exp()-1
        delta=L*F*q/(1-I(np.minimum(L.h,F.h))*q)
        change=F*dc+L*du+(u-c+dc+du)*delta
        factor=at(stack([(1-c)*F+(1-u)*L,c*F+u*L]),bits[:,j])
        # positive upper bound for product difference, all cross terms
        diff=I(diff.h)*(I(factor.h)+I(change.h))+I(base.h)*I(change.h)
        base=I(base.h)*I(factor.h)
    ratio=(red(I(diff.h)*I(mass.h))+2**-80)/at(P,ix)
    return dict(min_gap=min(a[0] for a in gaps),deletion=gaps,
                relative=float(ratio.h.max()),max_width=float(width.max()),
                m1=int(counts@bits[:,0]),slope=co[0,0])

def cutoff(hits,limit,side):
    n=2000
    h=I(hits)/n
    # Maximal lower and minimal upper dyadic exclusions, inward bisection.
    a,b=(0.,hits/n) if side<0 else (hits/n,1.)
    for _ in range(36):
        q=(a+b)/2
        D=logI(I([h.l],[h.h])/q)*hits+logI((1-I([h.l],[h.h]))/(I(1)-q))*(n-hits)
        if (D.l[0]>limit)==(side<0):a=q
        else:b=q
    return a if side<0 else b
if __name__=='__main__':
    for row in jets:
        k,M,s,H,T,err,r,R,b,j=geom(row)
        witness=np.load(f'proof{row}.npz')
        groups=[analytic(row,g,k,M,T,witness) for g in range(3)]
        hits=sum(x['m1'] for x in groups)
        D=np.load(f'jet{row}.npz')['gap']
        gap=sum(I(x['min_gap']) for x in groups)-I(groups[0]['slope'])*20
        assert gap.l>0 and b[-31]<.01 and abs(witness['h'][-31])+witness['axes'][-31]<.01
        print(json.dumps(dict(row=row,groups=groups,M1=hits,margin=float(gap.l),
                   excluded=[cutoff(hits,D[1],side) for side in (-1,1)],cost=cost())),flush=True)
