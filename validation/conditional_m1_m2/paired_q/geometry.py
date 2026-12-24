from paired import *
from adaptive import continuous,rules,retained
def norm(x):
    v=I(ab(x).ravel())
    return float(up(np.sqrt((v*v).sum().h)))
def solve(C,B):
    # Roundoff and uncertain matrices: residual error in every column.
    m=audit(C)[0]
    X=I(np.linalg.solve(mid(C),mid(B)))
    R=mm(C,X)-B
    rad=[float((I(norm(at(R,np.s_[:,i])))/m).h) for i in range(X.l.shape[1])]
    return X+sym(np.array(rad))
def rad(x):return norm(x-mid(x))
def score_cov(parts):
    N=sum(x.l.shape[1] for x in parts)
    T=C=I(0)
    for x in parts:
        n=x.l.shape[1]
        total=mm(x,I(np.ones((n,1))))
        v=x-total/n
        C+=mm(v,tr(v))*n/(N*(n-1))
        T+=total
    return T/I(down(np.sqrt(N)),up(np.sqrt(N))),C
def mat(p):
    # Physical H1 absolute a,b, g,u slots. Score basis = tested differences, asymptotes, levels.
    delta=[i for i,k in enumerate(p.keys) if k[0] in ('a','b') and k[1]==2 and k[2] in groups[1:]]
    gam=[i for i,k in enumerate(p.keys) if k[0] in ('c','u')]
    ix=delta+gam+[i for i in range(len(p.x)) if i not in delta+gam]
    T=np.eye(len(ix))[:,ix]
    assert len(delta)==4
    for i in delta:T[i,ix.index(p.keys.index((p.keys[i][0],2,groups[0],0)))]=1
    return T,ix
def store_group(p,g,K):
    x=p.x[p.maps[g]]
    mu,v=x[-2:] if g else (0.,1.)
    pars=x[:12*K].reshape(12,K)
    if K==3:pars=np.c_[pars,np.ones(12)]
    sd=I(down(v),up(v))
    co=[list(map(I,row)) for row in pars]
    return co,sd,mu
def ids(y):
    return y@np.r_[2**np.arange(6,12),2**np.arange(6)]
def geometry(p,Y,role,rec,projected=False):
    K=int(p.model[0]);a=len(Y[0])//10*K;A=3*a;b=3000-A
    co={g:dict(mean=float(p.latent_sources[j][0]),var=float(p.latent_sources[j][1]),items=[]) for j,g in enumerate(groups)}
    for g,j in zip(groups,range(3)):
        co[g]['items']=[dict(zip(['discrimination','difficulty','guessing','upper'],row)) for row in p.x[p.maps[j]][:12*K].reshape(12,K)]
    h=point(K,Y[:,:a],co,'H1')
    T,order=mat(h)
    F=G=I(0);scores=[];rec['U']=[]
    for g in range(3):
        par,sd,mu=store_group(h,g,K)
        rec.setdefault('rules',[]).append(rules(mu,sd,par))
        P,J,D=retained(g) if rec.get('retained') else continuous(K,mu,sd,par)
        # Convert derivative of 1-u back to u. Reference group has fixed latent coordinates.
        M=np.zeros((12*K+2,len(h.x)))
        M[:len(h.maps[g])]=T[h.maps[g]]
        if K==4:M[3:48:4]*=-1
        F+=mm(mm(I(M.T),J),I(M))/3
        pat=ids(Y[g])
        if not projected:
            u,t=U(np.bincount(pat[a:],minlength=4096),P,1000-a,a)
            rec['U'].append([u.pair(),t.pair()])
        scores.append(mm(I(M.T),at(D,np.s_[:,pat[a:]])))
        G+=mm(mm(I(M.T),at(D,np.s_[:,pat[:a]])),I(np.ones((a,1))))/A
    if not projected:
        raw=at(G,np.s_[4:,0]) if role=='H0' else mm(I(np.linalg.solve(T.T,np.eye(len(T)))),G)
        if role=='H0':
            keyidx=[i for i in order[4:]]
            x=h.x[keyidx];l,u=h.bounds[keyidx].T
        else:x=h.x;l,u=h.bounds.T
        r=ab(raw).reshape(-1).copy()
        for j,v in enumerate(x):
            if v==l[j]:r[j]=max(0.,raw.h.ravel()[j])
            if v==u[j]:r[j]=max(0.,-raw.l.ravel()[j])
        rec['normal']=norm(I(r))
        if rec['normal']>A**(-.75) or max(r)>1e-5:return 'continuous normal residual'
        if any(x[1]>y[0] or max(x[1]-x[0],y[1]-y[0])>1/a for x,y in rec['U']):return 'holdout U'
    rec['full']=audit(F)
    S,rec['regular_profile']=schur(F,4+12*(K-2))
    J,rec['efficient']=schur(F,4)
    if rad(F)>b**(-.75):return 'information precision'
    if role=='H1' and not projected:
        X=mm(I(np.linalg.solve(T,np.eye(len(T)))),I(h.x[:,None]))
        d=at(X,np.s_[:4,:])
        sw=mm(mm(tr(d),J),d)*A
        threshold=4+4*I(3000).log()
        rec['switch']=[float(sw.l.item()),float(sw.h.item())]
        if sw.h.item()<=threshold.l:
            lo,hi=h.bounds[order].T.copy()
            lo[:4]=-np.inf;hi[:4]=np.inf
            z,rec['projection']=project(F,mid(X).ravel(),lo,hi,4,A,box=X)
            rec['z']=z.tolist()
            zz=T@z
            if not h.feasible(zz) or h.boundary_diagnostics(zz)['computational_walls']:return 'projection wall'
            # Reconstruct absolute point in the same chart, no refit.
            for j,g in enumerate(groups):
                vals=zz[h.maps[j]]
                for row,par in zip(vals[:12*K].reshape(12,K),co[g]['items']):
                    for key,val in zip(par,row):par[key]=float(val)
                if j:co[g].update(mean=vals[-2],var=vals[-1]**2)
            zpoint=point(K,Y[:,:a],co,'H1')
            if not np.array_equal(zpoint.x,zz):raise ArithmeticError('projection representation')
            sh=InformationSession('projected')
            rec['projected_observed']={q:information_metrics(sh.information(zpoint,q)) for q in ('native','common')}
            rec['projected']={'coefficients':co}
            return geometry(zpoint,Y,role,rec['projected'],True)
        if sw.l.item()<=threshold.h:return 'ambiguous switch'
    import solve_q
    W=tr(solve_q.project(at(F,np.s_[4:,4:]),at(F,np.s_[4:,:4])))
    T0=I(np.c_[np.eye(4),-W.h],np.c_[np.eye(4),-W.l])
    Z0,C0=score_cov(scores)
    Z=mm(T0,Z0);C=mm(mm(T0,C0),tr(T0))
    rec['C']=[C.l.tolist(),C.h.tolist()];rec['Z']=[Z.l.tolist(),Z.h.tolist()]
    rec['cov']=audit(C);rec['radii']=[rad(C),rad(Z)/np.sqrt(b)]
    if max(rec['radii'])>b**(-.75):return 'studentization precision'
    if role=='H0':
        proof=solve_q.certificate(Z,C)
        rec['certificate']=proof
        rec['halfQ']=[x/2 for x in proof['Q']]
        rec['tail']=proof['tail']
        if np.diff(rec['tail'])[0]>min(.01,1/np.log(b+2)):return 'tail width'
    return 'complete'
