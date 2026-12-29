"""Dense projections written from the definitions: components, SS, df and D-study coefficients for all designs.

Usage: PYTHONPATH=.:validation/gtheory_rebuild python projections.py PART PARTS
"""
import sys, itertools, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from core import gtheory as G; import cases as C
part,of=map(int,sys.argv[1:3])
def Z(d,t): return pd.get_dummies(pd.Series(list(map(tuple,d[t.split(':')].values)))).to_numpy(float)
def proj(X):
    u,s,_=np.linalg.svd(X,full_matrices=False); u=u[:,s>1e-9*s[0]]; return u
def components(d,terms,y,kind):
    n=len(y); one=np.ones((n,1)); zs=[Z(d,t) for t in terms]
    if kind=='henderson1':
        Q=[proj(one)]+[proj(z) for z in zs]; T=[((u.T@y)**2).sum() for u in Q]+[y@y]
        M=[[n]+[((u.T@z)**2).sum() for z in zs]+[u.shape[1]] for u in Q]+[[n]+[n]*len(zs)+[n]]
        s=np.linalg.solve(np.array(M,float),T); return s[1:],None,None
    X=one; U=[proj(one)]
    for z in zs: X=np.hstack([X,z]); U.append(proj(X))
    U.append(np.eye(n)); g=lambda f:[f(U[k+1])-f(U[k]) for k in range(len(zs)+1)]
    SS=g(lambda u:((u.T@y)**2).sum()); M=np.array([g(lambda u:((u.T@z)**2).sum()) for z in zs]+[g(lambda u:u.shape[1] if u.shape[0]!=u.shape[1] else n)]).T
    return np.linalg.solve(M,SS),np.array(SS),M[:,-1]
def dcoef(plan,sizes,terms,rep,fixed=()):
    """Var(person mean) and half the variance of the difference of two persons, by listing the D-study observations."""
    f=plan['facets']; clo=set(plan['closure']['p']); lev=[range(2) if x in clo else range(int(sizes[x])) for x in f]
    d=pd.DataFrame(list(itertools.product(*lev,range(rep))),columns=[*f,'k']); st=[x for x in clo if x!='p']
    a=d.p.eq(0); b=d.p.eq(1)
    for x in st: a&=d[x].eq(0); b&=d[x].eq(0)
    out={}
    for t in [*terms,None]:
        m=np.eye(len(d)) if t is None else Z(d,t); u,v=m[a].mean(0),m[b].mean(0); out[t]=((u**2).sum(),((u-v)**2).sum()/2)
    return out
bad=[]; worst=dict(component=0,ss=0,df=0,tau=0,rel=0,abs=0,G=0,Phi=0); n=0; notes=[]
for c,(design,kind,d,k) in enumerate(C.cases()):
    if kind=='negative' or c%of!=part: continue
    f=G.design_plan(design)['facets']; r=G.analyze(d,design,{x:x for x in f},'score',estimators=('ANOVA',),**k); e=r['estimates']['ANOVA']; plan=r['plan']; terms=plan['random_terms']; m=k.get('moment_method','henderson1' if r['balanced'] else 'henderson1')
    y=d.score.to_numpy(float); y=y-y.mean(); fx=plan['fixed_terms']; lat=[t for t in G._lattice(plan) if t in terms]
    if fx or m=='henderson3':
        full=[*fx,*lat]; X=np.ones((len(y),1)); U=[proj(X)]
        for t in full: X=np.hstack([X,Z(d,t)]); U.append(proj(X))
        U.append(np.eye(len(y))); q=[(lambda f,a=a:f(U[a+1])-f(U[a])) for a in range(len(fx),len(full)+1)]
        S=[g(lambda u:((u.T@y)**2).sum()) for g in q]; M=np.array([[g(lambda u,z=Z(d,t):((u.T@z)**2).sum()) for t in lat]+[g(lambda u:u.shape[1])] for g in q]); w=np.linalg.solve(M,S); v=np.array([*(w[lat.index(t)] for t in terms),w[-1]])
    else: v=components(d,terms,y,m)[0]
    raw=e['table'].raw.to_numpy(float); scale=abs(v).max()
    if len(raw)!=len(v): notes.append((design,kind,'length',len(raw),len(v))); continue
    worst['component']=max(worst['component'],abs(raw-v).max()/scale); n+=1
    if abs(raw-v).max()>1e-8*scale: bad.append((design,kind,m,list(zip(e['table'].iloc[:,0],np.round(raw,4),np.round(v,4)))))
    if kind=='regular' and not fx:                       # balanced: classical decomposition
        v3,ss,df=components(d,terms,y,'henderson3'); t=e.get('anova'); 
        if t is not None:
            worst['ss']=max(worst['ss'],abs(t.ss.to_numpy(float)[:len(ss)]-ss).max()/ss.max()); worst['df']=max(worst['df'],abs(t.df.to_numpy(float)[:len(df)]-df).max())
        worst['component']=max(worst['component'],abs(raw-v3).max()/scale)
    use=dict(zip(terms,np.maximum(v[:-1],0))); use[None]=max(v[-1],0); rep=int(r['sizes'].get('rep',1)) if plan['replicated'] else 1
    if all(float(x).is_integer() for x in r['sizes'].values()) and kind in('regular','fixed') and r['balanced']:
        co=dcoef(plan,r['sizes'],terms,rep); clo=set(plan['closure']['p']); inside=lambda t:t is not None and set(t.split(':'))<=clo|set(plan['fixed'])
        tau=sum(use[t]*co[t][1] for t in terms if inside(t) and 'p' in t.split(':')); rel=sum(use[t]*co[t][1] for t in co)-tau; ab=sum(use[t]*co[t][0] for t in co if not(inside(t) and 'p' not in t.split(':')))-tau; q=e['coefficients']
        got={a:float(q[b]) for a,b in dict(tau='universe',rel='relative_error',abs='absolute_error',G='g',Phi='phi').items() if b in q}
        pass
        for a,x in dict(tau=tau,rel=rel,abs=ab,G=tau/(tau+rel),Phi=tau/(tau+ab)).items():
            if a in got:
                z=abs(got[a]-x)/max(1,abs(x)); worst[a]=max(worst[a],z)
                if z>1e-8: notes.append((design,a,got[a],x))
print('cases',n,{k:float('%.1e'%v) for k,v in worst.items()},notes[:6])
print(len(bad)); [print(b) for b in bad[:5]]; print(sorted({(b[1],b[2]) for b in bad}),len({b[0] for b in bad}))
