"""Full physical 75-coordinate Louis observed information for pure nominal 3D."""
import numpy as np
from scipy.special import logsumexp

def information(v,x,nodes,weights):
    v=np.asarray(v,float);x=np.asarray(x,int);nodes=np.asarray(nodes,float);weights=np.asarray(weights,float)
    assert v.shape==(75,) and x.ndim==2 and x.shape[1]==12 and np.all((x>=-1)&(x<4))
    J=12;N=len(x);Q=len(nodes);groups=np.repeat(np.arange(3),4)
    a=v[:72].reshape(12,6);A=np.c_[np.zeros(J),a[:,:3]];D=np.c_[np.zeros(J),a[:,3:]]
    eta=nodes[:,groups,None]*A[None,:,:]+D[None,:,:]
    logp=eta-logsumexp(eta,axis=2,keepdims=True);p=np.exp(logp)
    assert np.all(p>0) and np.all(weights>0)
    pairs=((0,1),(0,2),(1,2));S=np.eye(3);E=[]
    for r,(i,j) in zip(v[-3:],pairs):
        S[i,j]=S[j,i]=r;u=np.zeros((3,3));u[i,j]=u[j,i]=1.;E.append(u)
    assert np.linalg.eigvalsh(S)[0]>0
    K=np.linalg.inv(S)
    lm=np.log(weights)-.5*np.linalg.slogdet(S)[1]-.5*np.sum((nodes@K-nodes)*nodes,axis=1)
    lm-=logsumexp(lm);mass=np.exp(lm)
    proj=nodes@K
    dr=np.column_stack([proj[:,i]*proj[:,j]-K[i,j] for i,j in pairs])
    hr=np.empty((Q,3,3))
    for i,e in enumerate(E):
        for j,f in enumerate(E):
            M=K@f@K@e@K+K@e@K@f@K
            hr[:,i,j]=.5*np.trace(K@f@K@e)-.5*np.einsum("qi,ij,qj->q",nodes,M,nodes)
    dc=dr-mass@dr
    massH=np.einsum("q,qij->ij",mass,hr)+(dc*mass[:,None]).T@dc
    patterns,freq=np.unique(x,axis=0,return_counts=True)
    total=0.;g=np.zeros(75);cov=np.zeros((75,75));qsum=np.zeros(Q);qobs=np.zeros((Q,J))
    for row,f in zip(patterns,freq):
        observed=np.flatnonzero(row>=0)
        assert len(observed)>0
        log=lm.copy();scores=np.zeros((Q,75));scores[:,-3:]=dc
        for j in observed:
            y=row[j];log+=logp[:,j,y]
            diff=np.eye(4)[y,1:]-p[:,j,1:]
            scores[:,6*j:6*j+3]=nodes[:,groups[j],None]*diff
            scores[:,6*j+3:6*j+6]=diff
        norm=logsumexp(log);post=np.exp(log-norm);total+=f*norm
        mean=post@scores;g+=f*mean;centered=scores-mean
        weighted=centered*np.sqrt(post*f)[:,None];cov+=weighted.T@weighted
        qsum+=f*post;qobs[:,observed]+=f*post[:,None]
    expected=np.zeros((75,75))
    # Complete-data logit second derivatives (missing items have no contribution).
    for j in range(J):
        pfree=p[:,j,1:]
        C=np.eye(3)[None,:,:]*pfree[:,:,None]-pfree[:,:,None]*pfree[:,None,:]
        z=nodes[:,groups[j]];q=qobs[:,j]
        aa=-np.einsum("q,qij->ij",q*z*z,C)
        ad=-np.einsum("q,qij->ij",q*z,C)
        dd=-np.einsum("q,qij->ij",q,C)
        expected[6*j:6*j+6,6*j:6*j+6]=np.block([[aa,ad],[ad,dd]])
    expected[-3:,-3:]=np.einsum("q,qij->ij",qsum,hr)-N*massH
    info=-(expected+cov)
    assert np.isfinite(info).all() and np.max(abs(info-info.T))<=1e-8
    return float(total),g,(info+info.T)/2
