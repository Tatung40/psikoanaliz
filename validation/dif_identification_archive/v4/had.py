import numpy as np, json, sys, time
D=sys.argv[1];K=int(sys.argv[2]);Lw=int(sys.argv[3]);t0=time.process_time()
Asl=(.85,1.25,1.1,1.4,.9,1.05,1.2,.8,1.3,1,1.5,.95);Bdf=(-1.6,-1.2,-.4,-.8,-.1,.1,.4,.7,1,1.3,1.6,-.6)
g_=np.full(12,.12);u_=np.full(12,.92 if K==4 else 1.)
if Lw:g_[[0,2,6]]=0
if Lw and K==4:u_[[1,2,7]]=1
geo=[(np.c_[Asl,Bdf,g_,u_],m,s) for m,s in ((0.,1.),(-.5,1.2),(.5,.9))]
z=np.arange(-36,37)/4;w=np.exp(-z*z/2)/np.sqrt(2*np.pi)/4
Y=((np.arange(4096)[:,None]>>np.arange(11,-1,-1))&1).astype(float);N=12*K+2
src=open(D+'/../screen3.py').read()
exec(src[src.index("def arrays"):src.index("def prob")]);exec(src[src.index("def isq"):src.index("info=[]")])
fd=open(D+'/../fd.py').read();exec(fd[fd.index("def scores"):fd.index("def psi_at")])
def chart(kind,gr,it,ot):
    lab=[]
    for g in gr[1:]:
        if kind!='unif':lab.append(('d',it,0,g))
        if kind!='non':lab.append(('d',it,1,g))
    d=len(lab);lab+=[('c',j,k) for j in range(12) for k in range(2,K)]+[('r',j,k) for j in range(12) for k in range(2)]
    for g in gr[1:]:
        if kind=='non':lab.append(('d',it,1,g))
        lab+=[('s',ot,k,g) for k in ([1] if kind=='unif' else [0,1])]+[('m',g),('v',g)]
    B={}
    for g in gr:
        X=np.zeros((N,len(lab)))
        for i,l in enumerate(lab):
            if l[0] in 'cr' or (l[0] in 'ds' and l[3]==g):X[l[1]*K+l[2],i]=1
            elif l[0]=='m' and l[1]==g:X[-2,i]=1
            elif l[0]=='v' and l[1]==g:X[-1,i]=1
        B[g]=X
    return d,lab,B
slots=[(k,gr,it) for gr in ((0,1,2),(0,1),(0,2),(1,2)) for k in ('omni','unif','non') for it in (2,6)]

from scipy.linalg import hadamard
from scipy.optimize import lsq_linear
from scipy.stats import chi2,ncx2
AR=[arrays(*g) for g in geo];Ps=[a[0].sum(1) for a in AR]
S=[np.concatenate([np.einsum('pn,pnk->pk',a[0][c]/P[c][:,None],a[1][c]) for c in np.array_split(np.arange(4096),16)]) for a,P in zip(AR,Ps)]
Fg=[(s.T*p)@s for s,p in zip(S,Ps)];ref=json.load(open(f'{D}/s4_{K}{Lw}.json'))['slots']
si=[(x['kind'],len(x['gr']),x['it']) for x in ref]
for kind in ('omni','non'):
    gr=(0,1,2);d,lab,Bs=chart(kind,gr,2,6);I=sum(Bs[g].T@Fg[g]@Bs[g] for g in gr)/3;r=ref[si.index((kind,3,2))]
    lo=np.tile([.1,-6,0,0][:K],12);up=np.tile([5,6,.5,.5][:K],12)
    base=np.concatenate([np.r_[x[:4]][:K] if K==3 else np.r_[x[:3],1-x[3]] for x in geo[0][0]])
    def m_exact(h):
        o=[];It=0
        for g in gr:
            v=Bs[g]@np.r_[np.zeros(d),h];it,mu,sd=geo[g];q=v[:-2].reshape(12,K);it=it.copy();it[:,:3]+=q[:,:3]
            if K==4:it[:,3]-=q[:,3]
            p,s=scores(it,mu+v[-2],sd+v[-1]);o.append(s);It=It+Bs[g].T@((s.T*p)@s)@Bs[g]/3
        W=np.linalg.solve(It[d:,d:],It[d:,:d]).T;m=0;V=0
        for g,s in zip(gr,o):
            e=s@(np.c_[np.eye(d),-W]@Bs[g].T).T;mg=Ps[g]@e;m=m+mg/3;V=V+((e.T*Ps[g])@e-np.outer(mg,mg))/3
        return float(m@np.linalg.solve(V,m))
    ev,Q=np.linalg.eigh(I[d:,d:]);nu=len(ev);Hd=hadamard(64)[1:33,1:nu+1];Ch=np.linalg.cholesky(I[d:,d:]).T
    lb=np.full(nu,-np.inf);ub=np.full(nu,np.inf)
    for i,l in enumerate(lab[d:]):
        if l[0] in 'cr':jj=l[1]*K+l[2];lb[i]=lo[jj]-base[jj]-1e-12;ub[i]=up[jj]-base[jj]+1e-12
        if l[0]=='v':lb[i]=-.7
    a,b=(900,2100) if K==3 else (1200,1800);cr=chi2.isf(.05,d);out=[]
    for row in Hd:
        h=Q@(row/np.sqrt(ev*a));x=lsq_linear(Ch,Ch@h,(lb,ub),tol=1e-12).x if ((h<lb)|(h>ub)).any() else h
        out.append((b*m_exact(x),float(a*x@I[d:,d:]@x)))
    lam=np.array([o[0] for o in out]);pred=b*r['S2']/(4*a*a)/(1+r['kap']/a)
    print(K,Lw,kind,'a',a,'b',b,'mean radius^2/nu %.2f'%(np.mean([o[1] for o in out])/nu),'lambda mean %.3f max %.3f'%(lam.mean(),lam.max()),'quadratic prediction %.3f'%pred,'mean size at points %.4f'%ncx2.sf(cr,d,lam).mean(),'predicted %.4f'%ncx2.sf(cr,d,pred),'cpu',round(time.process_time()-t0,1),flush=True)
