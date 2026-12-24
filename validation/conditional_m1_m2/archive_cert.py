"""Interval congruence eigenvalue tests and independent moving-rule checks."""
from archive_jet import *
def mid(A):return (A.l+A.h)/2
def mul(M,A):return mask(np.maximum(M,0),A)-mask(np.maximum(-M,0),A)
def spectral(A):
    Q=np.linalg.eigh(mid(A))[1].T.copy()
    B=mul(Q,tr(mul(Q,A)))
    D=mul(Q,I(Q.T))-np.eye(len(Q))
    r=red(I(ab(D))).h.max()
    assert r<1
    diag=np.diag(B.l)
    off=ab(B).copy();np.fill_diagonal(off,0)
    gl=down(diag-red(I(off)).h).min()
    gu=up(np.diag(B.h)+red(I(off)).h).max()
    # Rayleigh on first computed vector gives upper bound on minimum
    return [float((I(gl)/I(down(1-r),up(1+r))).l),
            float((I(B.h[0,0])/I(down(1-r),up(1+r))).h),
            float((I(gu)/I(down(1-r),up(1+r))).h)]

def profile(H,s,p,rmat,rscore):
    A=at(H,np.s_[:p,:p]);B=at(H,np.s_[:p,p:]);C=at(H,np.s_[p:,p:])
    amin=spectral(C)[0]
    assert amin>0
    W=np.linalg.solve(mid(C),mid(B).T).T
    R=mul(W,C)-B
    # Frobenius norm <= entrywise absolute sum.
    bound=lambda x:red(I(ab(x).ravel())).h
    rho=(I(bound(R))/amin).h
    # Complete the square with the approximate profiling map. Remaining
    # negative correction has norm at most ||R||^2 / amin.
    T=np.c_[np.eye(p),-W]
    S=mul(T,tr(mul(T,H)))+sym(up(rho*bound(R)))
    u=at(s,np.s_[p:])
    eff=at(s,np.s_[:p])-mul(W,u)+sym(up(rho*bound(u)))
    spec=spectral(S)
    return dict(first_schur_diagonal_lower=float(S.l[0,0]),efficient_gradient_enclosed=bool(np.all((eff.l<=rscore)&(rscore<=eff.h))),max_deff=float(np.max(abs(mid(eff)-rscore))),nuisance_min=amin,schur=spec,schur_maxerr=float(np.max(abs(mid(S)-rmat))),
                schur_enclosed=bool(np.all((S.l<=rmat)&(rmat<=S.h))),
                schur_width=float(up(np.max(S.h-S.l))),efficient_gradient_width=float(up(np.max(eff.h-eff.l))),
                gradient_per_person=mid(eff).tolist())

def check(row):
    k=3 if row<76 else 4
    p=4+12*(k-2);n=p+32
    z=np.load(f'jet{row}.npz')
    H=I(*z['h']);s=I(*z['s'])
    ref=np.fromfile(f'r{row}.bin','<f8')
    R=ref[2+n:2+n+n*n].reshape(n,n).T
    r=ref[2:2+n]
    q=np.fromfile(f'prof{row}.bin','<f8')
    a=profile(H,s,p,ref[-p*p:].reshape(p,p).T,q[2:])
    a.update(row=row,loglik=z['ll'].tolist(),gap=z['gap'].tolist(),ll_R=float(ref[0]),
             ll_error=abs(float(ref[0]-np.mean(z['ll']))),
             max_ds=float(np.max(abs(mid(s)-r))),max_dH=float(np.max(abs(mid(H)-R))),
             R_enclosed=bool(z['ll'][0]<=ref[0]<=z['ll'][1] and z['gap'][0]<=ref[1]<=z['gap'][1]
                             and np.all((s.l<=r)&(r<=s.h)) and np.all((H.l<=R)&(R<=H.h))))
    # Unshift to native physical H1 coordinates, or restrict to H0.
    M=np.eye(n)
    if row%2:M=M[4:]
    else:
        M[p+4,0]=M[p+4,2]=M[p+5,1]=M[p+5,3]=-1
    own=mul(M,tr(mul(M,H)))
    score=mul(M,s)
    a['own']=spectral(own)
    a['own_R_extremes']=q[:2].tolist()
    assert a['own'][0]<=q[0]<=a['own'][1] and q[1]<=a['own'][2]
    a['own_condition_upper']=float(up(a['own'][2]/a['own'][0])) if a['own'][0]>0 else None
    pars=unpack(row,0)[1]
    gamma=np.array([[v[2],1-v[3]][:k-2] for v in pars]).ravel()
    for tol,tag in [(0,'exact'),(1e-6,'activity')]:
        e=ab(score).copy()
        start=0 if row%2 else 4
        for j in np.flatnonzero(gamma<=tol):
            e[start+j]=max(0,score.h[start+j])
        a[tag]=dict(faces=int(sum(gamma<=tol)),linf_upper=float(e.max()),l2_upper=float(up(np.sqrt(red(I(e)*e).h))))
    # Jensen bound on possible gain along each free mean, no refit.
    gain=I(0)
    for g in (1,2):
        m=at(s,p+28+2*(g-1))
        v=unpack(row,g)[0][1]
        gain=gain+m*m*2000*2000*v/800
    a['schur_eigen_R']=float(np.linalg.eigvalsh(ref[-p*p:].reshape(p,p))[0])
    a['mean_gain_lower']=float(max(0,gain.l))
    return a

if __name__=='__main__':
    rows={i:check(i) for i in (45,44,77,76)}
    for i,t in [(45,57.86359783079752),(77,57.0220266477736)]:
        d=2*(I(*rows[i-1]['loglik'])-I(*rows[i]['loglik']))
        rows[i]['continuous_lr']=d.pair()
        rows[i]['delta_archive_upper']=float(ab(d-t))
    print(json.dumps(rows,indent=2))
