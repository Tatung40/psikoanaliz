import sys,json,time
sys.path.insert(0,sys.argv[1]);from common import *
K=int(sys.argv[2]);t0=time.process_time();L2=arb(2).log()
def cdf(ps,k):
    c=[arb(1)]+[arb(0)]*k
    for p in ps:
        for m in range(k,0,-1):c[m]=c[m]*(1-p)+c[m-1]*p
        c[0]*=1-p
    return sum(c,arb(0))
def group(P,s,k):
    # M5 = bit 7, M6 = bit 6 of the 12-bit index
    U=arb(0)
    for want in (2,1):
        ps=[]
        for hi_ in range(16):
            for lo_ in range(64):
                b=hi_<<8|lo_;c=[P[b|(ab<<6)] for ab in range(4)];m=sum(c,arb(0))
                x=s*c[want]*(-s*m).exp();ps.append(arb(x.lower()))
        U+=cdf(ps,k)
    pn=(s*arb(s).log()-s-arb(s+1).lgamma()).exp()
    return arb((U/pn).upper())
res={}
tab={}
def T(L,G,n):
    key=(L if G==2 or L<2 else 1,G,n if (L in(2,4) and G==2) else 0)
    if key not in tab:tab[key]=ptable(*law(K,L,n)[G])[3]
    return key,tab[key]
memo={}
for n,sizes in ((1000,(100,300)),(8000,(400,1200))):
    for s in sizes:
        for L in range(6):
            r={}
            for name,gr in (('joint',(0,1,2)),('12',(0,1)),('13',(0,2)),('23',(1,2))):
                tot=s*len(gr);k=0
                while 4**(k+1)<=tot:k+=1     # floor(log tot / log 4), integer comparison
                v=arb(1)
                for G in gr:
                    key,P=T(L,G,n);kk=(key,s,k)
                    if kk not in memo:memo[kk]=group(P,s,k)
                    m=memo[kk];v*=m if hi(m)<1 else arb(1)
                r[name]=(k,hi(v))
            res[f'{n}/{s}/law{L}']=r
mass=max(abs(hi(sum(p,arb(0))-1)) for p in tab.values())
json.dump(res,open(f'{sys.argv[1]}/pb{K}.json','w'))
w={}
for key,r in res.items():
    s=key.split('/')[1]
    for nm,(k,v) in r.items():
        q_=('joint' if nm=='joint' else 'pair');w.setdefault((s,q_),[k,0,'']);
        if v>w[(s,q_)][1]:w[(s,q_)]=[k,v,key+' '+nm]
print(K,'PL mass defect',mass,'min p lower',min(lo(x) for p in tab.values() for x in p),{f'{a}:{b}':v for (a,b),v in w.items()},'cpu',round(time.process_time()-t0,1))
