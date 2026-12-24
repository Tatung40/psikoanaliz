# Deterministic population geometry at registered law 1 (stage_a.table, law=1). No data, no draws.
import numpy as np,sys,json
from scipy.optimize import minimize
A0=np.array([.85,1.25,1.10,1.40,.90,1.05,1.20,.80,1.30,1.00,1.50,.95]);B0=np.array([-1.6,-1.2,-.4,-.8,-.1,.1,.4,.7,1.0,1.3,1.6,-.6])
MU=[0,-.5,.5];SD=[1,1.2,.9];z=np.arange(-288,289)/24;w=np.exp(-z*z/2)/np.sqrt(2*np.pi)/24
BOX={'a':(.1,5),'b':(-6,6),'g':(0,.5),'u':(.5,1)}
def truth(K):
    g=np.where(np.isin(np.arange(12),[0,2,6]),0,.12);u=np.ones(12) if K==3 else np.where(np.isin(np.arange(12),[1,2,7]),1,.92)
    return [np.c_[A0,B0,g,u].copy() for _ in range(3)]          # per-group item tables (a,b,g,u)
def law(par,gi,K,der=False):
    th=MU[gi]+SD[gi]*z;f=[];d=[]
    for j in range(12):
        a,b,g,u=par[j];r=th-b;L=1/(1+np.exp(-a*r));F=1/(1+np.exp(a*r));P=g+(u-g)*L
        f.append((1-P,P));v=(u-g)*L*F;d.append([v*r,-a*v,F,L][:K])
    def half(js,sub=None,k=None):
        T=np.ones((1,len(z)))
        for j in js:
            if j==sub:f0,f1=-d[j][k],d[j][k]
            elif sub=='lat':f0,f1=f[j]
            else:f0,f1=f[j]
            T=np.vstack([T*f0,T*f1])                              # pattern bit order: item js[0] slowest
        return T
    H1,H2=half(range(6)),half(range(6,12))
    P=((H1*w)@H2.T).ravel()
    if not der:return P
    D={}
    for j in range(12):
        for k in range(K):
            D[(j,k)]=(((half(range(6),j,k) if j<6 else H1)*w)@(half(range(6,12),j,k) if j>=6 else H2).T).ravel()
    D['mu']=((H1*w*z/SD[gi])@H2.T).ravel();D['sd']=((H1*w*(z*z-1)/SD[gi])@H2.T).ravel()
    return P,D
def chart(K,role):
    # coordinates: common (j,k) for all items; M7 (j=6) a,b group-specific in F1,F2; latent mu,sd F1,F2; H1 adds M3 (j=2) a,b in F1,F2
    co=[('c',j,k) for j in range(12) for k in range(K)]
    co+=[('g',gi,6,k) for gi in (1,2) for k in (0,1)]+[('lat',gi,s) for gi in (1,2) for s in ('mu','sd')]
    if role=='H1':co=[('g',gi,2,k) for gi in (1,2) for k in (0,1)]+co   # delta first
    return co
def jac(par,K,role):
    co=chart(K,role);out=[]
    for gi in range(3):
        P,D=law(par[gi],gi,K,True);M=np.zeros((len(co),4096))
        for c,key in enumerate(co):
            if key[0]=='c':
                j,k=key[1],key[2]
                over=(j==6 and k<2 and gi>0) or (role=='H1' and j==2 and k<2 and gi>0 and False)
                if not over:M[c]=D[(j,k)]
            elif key[0]=='g' and key[1]==gi:M[c]=D[(key[2],key[3])]
            elif key[0]=='lat' and key[1]==gi:M[c]=D[key[2]]
        out.append((P,M))
    return co,out
def fisher(out,n):return sum(n*(M/P)@M.T for P,M in out)
if __name__=='__main__':
    res={}
    for K,n in ((3,300),(4,400)):
        par=truth(K);co,out=jac(par,K,'H0');I=fisher(out,n);ev=np.linalg.eigvalsh(I)
        se=np.sqrt(np.diag(np.linalg.inv(I)));rows=[]
        for c,key in enumerate(co):
            if key[0]!='c':continue
            j,k=key[1],key[2];nm='abgu'[k];x=par[0][j][k];lo,hi=BOX[nm]
            dist=[(x-lo)/se[c] if nm!='g' or x>0 else np.inf,(hi-x)/se[c] if nm!='u' or x<1 else np.inf]
            if nm=='g':dist[0]=np.inf      # g=0 genuine face
            if nm=='u':dist[1]=np.inf      # u=1 genuine face
            rows.append((f'M{j+1}',nm,x,se[c],min(dist)))
        rows.sort(key=lambda r:r[4])
        print(f'{K}PL pilot n={n}/group: lambda_min(I)={ev[0]:.4g} cond={ev[-1]/ev[0]:.3g}; 8 smallest wall z-distances:')
        for r in rows[:8]:print('   %s %s truth=%.3g se=%.3g z_wall=%.2f'%r)
        res[K]=rows
    json.dump({k:[list(map(lambda v:v if isinstance(v,str) else float(v),r)) for r in v] for k,v in res.items()},open('z.json','w'))
