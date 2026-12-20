"""Pilot-only physical likelihood/score diagnostics; never releases public inference."""
import numpy as np
from scipy.special import expit, log_expit, logsumexp


def item_terms(model, p, theta):
    """Probabilities and physical derivatives, independently difference-tested.

    Derivative axis follows a,b for binary; a,ordered thresholds for GRM;
    a,physical steps for GPCM/PCM. Fixed slopes are removed by the slot map.
    """
    a = float(p['a']); theta = np.asarray(theta)
    if model in ('1PL','2PL'):
        eta=a*(theta-p['b']); s = expit(eta); q=expit(-eta); h=s*q
        prob=np.column_stack((q,s))
        da=np.column_stack((-h*(theta-p['b']),h*(theta-p['b'])))
        db=np.column_stack((a*h,-a*h))
        return prob, [da,db], np.column_stack((-a*h,a*h))
    if model=='GRM':
        b=np.asarray(p['thresholds']); eta=a*(theta[:,None]-b); s=expit(eta); h=np.exp(log_expit(eta)+log_expit(-eta))
        if np.any(np.diff(b)<=0): raise ValueError('Invalid ordered thresholds')
        middle=log_expit(eta[:,:-1])+log_expit(-eta[:,1:])+np.log(-np.expm1(-a*np.diff(b)))[None,:]
        prob=np.exp(np.column_stack((log_expit(-eta[:,0]),middle,log_expit(eta[:,-1]))))
        da0=(theta[:,None]-b)*h; da=np.column_stack((np.zeros(len(theta)),da0))-np.column_stack((da0,np.zeros(len(theta))))
        deriv=[da]
        for k in range(len(b)):
            d=np.zeros_like(prob); d[:,k]=a*h[:,k]; d[:,k+1]=-a*h[:,k]; deriv.append(d)
        d0=a*h; dt=np.column_stack((np.zeros(len(theta)),d0))-np.column_stack((d0,np.zeros(len(theta))))
        return prob,deriv,dt
    if model not in ('PCM','GPCM'): raise ValueError('Unsupported pilot model')
    steps=np.asarray(p['steps']); k=np.arange(len(steps)+1); c=np.r_[0.,np.cumsum(steps)]
    z=theta[:,None]*k-c; eta=a*z; prob=np.exp(eta-logsumexp(eta,axis=1,keepdims=True))
    deriv=[prob*(z-(prob*z).sum(axis=1,keepdims=True))]
    for j in range(len(steps)):
        d=-a*(k>=j+1); deriv.append(prob*(d-(prob*d).sum(axis=1,keepdims=True)))
    d=a*k; dt=prob*(d-(prob*d).sum(axis=1,keepdims=True))
    return prob,deriv,dt


class PhysicalLikelihood:
    """Native normalized GH61 objective in physical library coordinates."""
    def __init__(self, model, groups, free_slopes, free_intercepts):
        # groups: ordered (label, complete responses, item dicts, mean, variance).
        self.model=model; self.groups=groups; self.keys=[]; self.values=[]; self.bounds=[]; self.slots={}
        self.n=sum(len(g[1]) for g in groups)
        def add(key,value,box):
            if key in self.keys:
                i=self.keys.index(key)
                if abs(self.values[i]-value)>1e-9: raise ValueError('Shared parameter disagreement')
                return i
            self.keys.append(key); self.values.append(float(value)); self.bounds.append(box); return len(self.keys)-1
        for gi,(g,y,items,mu,var) in enumerate(groups):
            for j,p in enumerate(items):
                names=['b'] if model=='1PL' else ['a','b'] if model=='2PL' else (['a'] if model not in ('PCM',) else [])+list(range(len(p.get('thresholds',p.get('steps',[])))))
                for name in names:
                    slope=name=='a'; label=g if j in (free_slopes if slope else free_intercepts) else '*'
                    value=p[name] if isinstance(name,str) else p['thresholds' if model=='GRM' else 'steps'][name]
                    self.slots[g,j,name]=add((name,j,label),value,(.1,5.) if slope else (-6.,6.))
            if gi:
                self.slots[g,'mu']=add(('mu',g),mu,(-np.inf,np.inf))
                self.slots[g,'sd']=add(('sd',g),np.sqrt(var),(np.sqrt(1e-6),np.inf))
        self.x=np.array(self.values); self.bounds=np.array(self.bounds)
        self.z,self.w=np.polynomial.hermite_e.hermegauss(61)

    def __call__(self,x):
        total=0.; score=np.zeros(len(x))
        for gi,(g,y,base,_,_) in enumerate(self.groups):
            mu=x[self.slots[g,'mu']] if gi else 0.; sd=x[self.slots[g,'sd']] if gi else 1.
            th=self.z; lw=np.log(self.w)-.5*((th-mu)/sd)**2-np.log(sd)+.5*th**2; lw-=logsumexp(lw)
            patterns,counts=np.unique(y,axis=0,return_counts=True); terms=[]; derivatives=[]
            for j,base_p in enumerate(base):
                p={k:(list(v) if isinstance(v,list) else v) for k,v in base_p.items()}
                for name in ('a','b'):
                    if (g,j,name) in self.slots: p[name]=x[self.slots[g,j,name]]
                field='thresholds' if self.model=='GRM' else 'steps'
                if field in p:
                    for k in range(len(p[field])): p[field][k]=x[self.slots[g,j,k]]
                prob,der,dt=item_terms(self.model,p,th)
                if not np.isfinite(prob).all() or np.any(prob<=0): raise ValueError('Invalid/tail-underflow probabilities; no clipping')
                terms.append(np.log(prob)); derivatives.append((prob,der,dt))
            joint=sum(lp[:,patterns[:,j]].T for j,lp in enumerate(terms))+lw
            ll=logsumexp(joint,axis=1); total+=counts@ll
            post=np.exp(joint-ll[:,None])*counts[:,None]; nk=post.sum(axis=0)
            for j,(prob,der,dt) in enumerate(derivatives):
                obs=post.T@np.eye(prob.shape[1])[patterns[:,j]]
                names=['a','b'] if self.model in ('1PL','2PL') else ['a']+list(range(prob.shape[1]-1))
                for name,d in zip(names,der):
                    if (g,j,name) in self.slots: score[self.slots[g,j,name]]+=np.sum(obs*d/prob)
            if gi:
                prior=np.exp(lw); hm=(th-mu)/sd**2; hs=(th-mu)**2/sd**3-1/sd
                score[self.slots[g,'mu']]=nk@(hm-prior@hm); score[self.slots[g,'sd']]=nk@(hs-prior@hs)
        return float(total),score


def diagnose(fun,x):
    """Native KKT, feasible finite differences, stable positive inactive information."""
    x=np.array(x,float); bounds=np.asarray(fun.bounds,float); lo,hi=bounds.T
    ll,score=fun(x); lower=abs(x-lo)<=1e-6; upper=abs(hi-x)<=1e-6; active=lower|upper
    projected=np.where(lower,np.maximum(score,0),np.where(upper,np.minimum(score,0),score))
    out=dict(loglik=ll,feasible=bool(np.isfinite(x).all() and (x>=lo-1e-9).all() and (x<=hi+1e-9).all()),
             active_bound=bool(active.any()),kkt=float(abs(projected).max()/fun.n),lambda_min=None,condition=None,curvature_stability=None,derivative_error=None)
    inactive=np.flatnonzero(~active)
    # Active fits are refused regardless of inactive curvature; preserve score evidence.
    if active.any(): out.update(eligible=False,reason='ACTIVE_BOUND'); return out
    errors=[]; matrices=[]
    try:
        for step in (1e-5,5e-6):
            numeric=[]
            for i in range(len(x)):
                h=min(step*max(1.,abs(x[i])),.25*(x[i]-lo[i]),.25*(hi[i]-x[i]))
                a=x.copy(); b=x.copy(); a[i]+=h; b[i]-=h
                numeric.append((fun(a)[0]-fun(b)[0])/(2*h))
            errors.append(float(abs(score-numeric).max()/fun.n))
        for step in (1e-4,5e-5):
            H=np.zeros((len(inactive),len(inactive)))
            for col,i in enumerate(inactive):
                h=min(step*max(1.,abs(x[i])),.25*(x[i]-lo[i]),.25*(hi[i]-x[i]))
                a=x.copy(); b=x.copy(); a[i]+=h; b[i]-=h
                H[:,col]=-(fun(a)[1][inactive]-fun(b)[1][inactive])/(2*h)
            matrices.append((H+H.T)/2)
        H1,H2=matrices; ev=np.linalg.eigvalsh(H2); scale=np.sqrt(np.maximum(abs(np.diag(H2)),np.finfo(float).tiny))
        out.update(derivative_error=max(errors),lambda_min=float(ev[0]),condition=float(ev[-1]/ev[0]) if ev[0]>0 else None,
                   curvature_stability=float(np.max(abs(H1-H2)/np.outer(scale,scale))))
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as error:
        out['diagnostic_error']=repr(error)
    out['eligible']=bool(out['feasible'] and out['kkt']<=1e-5 and out['derivative_error'] is not None and out['derivative_error']<=1e-5 and
                         out['lambda_min'] is not None and out['lambda_min']>0 and out['condition']<=1e8 and out['curvature_stability']<=.001)
    out['reason']='REGULAR_PILOT_DIAGNOSTIC_ONLY' if out['eligible'] else 'INVALID_INFORMATION_OR_STATIONARITY'
    return out
