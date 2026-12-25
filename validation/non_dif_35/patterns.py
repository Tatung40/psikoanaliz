"""Count sampling for C. No alternate fit, quadrature or initialization."""
from decimal import Decimal as D, localcontext
import numpy as np

SIZES = (0,18000,18000,18000,30000,30000,100000,100000)


def truth(index, form):
    if index not in range(1,8) or form not in ((0,1) if index==3 else (0,)):
        raise ValueError("unregistered profile")
    a0,b0,c,d = (('2','.5','.25','1') if index<4 else
                 ('1.2','0','.20','1') if index<6 else ('1.8','-.3','.15','.87'))
    for i in range(8):
        a = D(a0)+D('.6')*(2*(i%4)+i//4)/7
        b = D(b0)+(D(1) if index<6 else D('.6'))*i/7
        if form:
            a,b=a/D('1.15'),D('1.15')*b+D('.25')
        yield a,b,D(c),D(d)


def cutoffs(index,form):
    with localcontext() as ctx:
        ctx.prec=80
        items=list(truth(index,form))
        sums=[D(0)]*256
        for t in range(-180,181):
            x=D(t)/20
            v=[(-x*x/2).exp()]
            for a,b,c,d in items:
                y=(a*(x-b)).exp()
                p=(c+d*y)/(1+y)
                q=(1-c+(1-d)*y)/(1+y)
                v=[h*q for h in v]+[h*p for h in v]
            sums=[u+h for u,h in zip(sums,v)]
        total=sum(sums)
        acc=D(0)
        bounds=[]
        for h in sums[:-1]:
            acc+=h
            bounds.append(int(acc*(1<<64)/total))
        if any(b<=a for a,b in zip([0]+bounds,bounds+[1<<64])):
            raise ArithmeticError("empty probability bin")
        return np.array(bounds,dtype=np.uint64)


def generate(index,form,rng,folder):
    n=SIZES[index]
    cuts=cutoffs(index,form)
    edges=[0]+list(map(int,cuts))+[1<<64]
    np.savetxt(folder/'atoms.txt',[(b-a)/2**64 for a,b in zip(edges,edges[1:])])
    # Disjoint uniforms on the original person indices. The mask is fixed
    # before responses. Marginalization is deterministic pattern coarsening.
    mask=np.zeros((n,8),bool)
    if index in (2,5,7):
        mask=np.random.default_rng(2026120502).random(mask.shape)<.05
    draws=np.searchsorted(cuts,rng.bit_generator.random_raw(n),side="right")
    pow3=3**np.arange(8)
    rows=((draws[:,None]>>np.arange(8))&1)
    rows[mask]=2
    code=rows@pow3
    counts=np.bincount(code,minlength=3**8)
    distinct,where=np.unique(code,return_inverse=True)
    flat=(distinct[:,None]//pow3)%3
    x=flat[where.ravel()].astype(float)
    if not np.array_equal(x,rows) or not np.array_equal(np.bincount(where.ravel()),counts[distinct]):
        raise ArithmeticError("count expansion mismatch")
    x[x==2]=np.nan
    if not ((x==0).any(0)&(x==1).any(0)).all():
        raise ValueError("category refusal")
    return x
