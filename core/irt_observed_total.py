"""Exact observed-item total-score posterior; no pattern-EAP substitution or fitting."""
import numpy as np
from scipy.special import logsumexp

def rsm_total_grid(steps, sigma, masks, n_quadpts=241):
    b=np.asarray(steps,float);sigma=float(sigma)
    if b.ndim!=2 or not np.isfinite(b).all() or not np.isfinite(sigma) or sigma<=0:
        raise ValueError("Invalid item steps or latent scale.")
    J,m=b.shape
    if not 1<=J<=32 or not 1<=m<=10 or n_quadpts not in (241,481):
        raise ValueError("Unsupported exact-convolution dimensions/quadrature.")
    masks=sorted(set(map(int,masks)))
    if any(k<=0 or k>=2**J for k in masks):raise ValueError("Nonempty observed-item masks required.")
    z,w=np.polynomial.hermite.hermgauss(n_quadpts);theta=np.sqrt(2)*sigma*z;w=w/np.sqrt(np.pi)
    cum=np.c_[np.zeros(J),np.cumsum(b,axis=1)]
    eta=theta[:,None,None]*np.arange(m+1)[None,None,:]-cum[None,:,:]
    p=np.exp(eta-logsumexp(eta,axis=2,keepdims=True))
    cache={0:np.ones((n_quadpts,1))}
    def distribution(mask):
        if mask not in cache:
            bit=mask&-mask;j=bit.bit_length()-1;a=distribution(mask^bit)
            c=np.zeros((n_quadpts,a.shape[1]+m))
            for k in range(m+1):c[:,k:k+a.shape[1]]+=a*p[:,j,k,None]
            cache[mask]=c
        return cache[mask]
    result={}
    for mask in masks:
        d=distribution(mask);mass=w@d
        if np.any(mass<=0) or not np.isfinite(mass).all():raise ValueError("Unresolved total-score mass.")
        mean=(w*theta)@d/mass;var=(w*theta**2)@d/mass-mean**2
        if np.any(var<=0):raise ValueError("Nonpositive posterior variance.")
        result[mask]=dict(theta=mean,SD=np.sqrt(var),mass=mass)
    return result
