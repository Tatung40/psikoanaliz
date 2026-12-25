"""Validation-only Louis curvature and physical Newton correction."""
import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import norm, lognorm, beta


def grid(order=61):
    from mirt.estimation.quadrature import GaussHermiteQuadrature
    q = GaussHermiteQuadrature(order)
    return q.nodes.ravel(), q.weights.ravel()


def prepare(x, count=True):
    x = np.asarray(x, float)
    if x.ndim != 2 or not len(x) or not np.all(np.isnan(x) | (x == 0) | (x == 1)):
        raise ValueError("binary responses only")
    z = np.column_stack((x == 1, x == 0)).astype(float)
    return np.unique(z, axis=0, return_counts=True) if count else (z, np.ones(len(x)))


def box(k, j):
    return np.repeat([[.1, -6, 0, .5][:k], [5, 6, .5, 1][:k]], j, axis=1)


def prior(v, k, penalized):
    if not penalized:
        return 0., np.zeros_like(v), np.zeros_like(v)
    a, b, c, *upper = v.reshape(k, -1)
    val = (lognorm.logpdf(a,.5) + norm.logpdf(b,0,2) + beta.logpdf(c,2,8)).sum()
    g = np.r_[-(4*np.log(a)+1)/a, -b/4, 1/c-7/(1-c)]
    h = np.r_[(4*np.log(a)-3)/a**2, np.full_like(b,-.25), -1/c**2-7/(1-c)**2]
    if upper:
        d = upper[0]
        val += beta.logpdf(d,8,2).sum()
        g = np.r_[g, 7/d-1/(1-d)]
        h = np.r_[h, -7/d**2-1/(1-d)**2]
    return val, g, h


class Objective:
    def __init__(self, x, k, penalized, order=61, count=True):
        self.z, self.f = prepare(x, count)
        self.nodes, self.w = grid(order)
        self.k, self.j, self.map = k, x.shape[1], penalized
        self.lo, self.hi = box(k, self.j)

    def terms(self, v):
        if not (np.isfinite(v).all() and (v >= self.lo).all() and (v <= self.hi).all()):
            raise ValueError("infeasible")
        a,b,c,*u = v.reshape(self.k,-1)
        d = u[0] if u else 1.
        D = d-c
        if np.any(D <= 0):
            raise ValueError("flat")
        t = self.nodes[:,None]-b
        L, B = expit(a*t), expit(-a*t)
        P, Q = c+D*L, (1-d)+D*B
        logs = np.log(np.hstack((P,Q)))
        lp,g,h = prior(v,self.k,self.map)
        return a,t,L,B,D,P,Q,logs,lp,g,h

    def value(self, v, full=True):
        z,f,k,j = self.z,self.f,self.k,self.j
        a,t,L,B,D,P,Q,logs,lp,g,h = self.terms(v)
        r = z @ logs.T + np.log(self.w)
        ll = logsumexp(r,axis=1)
        post = np.exp(r-ll[:,None])
        wf = f[:,None]*post
        ones,zeros = np.split(wf.T @ z,2,axis=1)
        w = ones/P-zeros/Q
        s = L*B
        G = np.stack([D*s*t,-D*s*a,B,L][:k],-1)
        score = (G*w[:,:,None]).sum(0).T.ravel()+g
        if not full:
            return score
        # Within item E[-H]-E[ss'] cancels the squared-score term.
        # Cross-item second moments use joint indicator counts at each node.
        H = np.zeros((len(L),j,k,k))
        h2 = D*s*(B-L)
        H[:,:,0,0] = h2*t*t
        H[:,:,0,1] = H[:,:,1,0] = -a*h2*t-D*s
        H[:,:,1,1] = h2*a*a
        for idx,sign in enumerate([-1,1][:k-2],2):
            H[:,:,0,idx] = H[:,:,idx,0] = sign*s*t
            H[:,:,1,idx] = H[:,:,idx,1] = -sign*s*a
        mean = np.zeros((len(z),k*j))
        second = np.zeros((k*j,k*j))
        jj = np.arange(j)
        ii = jj[:,None]+j*np.arange(k)
        for q in range(len(P)):
            T = np.zeros((2*j,k*j))
            T[jj[:,None],ii] = G[q]/P[q,:,None]
            T[j+jj[:,None],ii] = -G[q]/Q[q,:,None]
            mean += post[:,q,None]*(z @ T)
            second += T.T @ (z.T @ (wf[:,q,None]*z)) @ T
        second[ii[:,:,None],ii[:,None,:]] = (w[:,:,None,None]*H).sum(0)
        I = mean.T @ (f[:,None]*mean)-second-np.diag(h)
        return float(f@ll),float(lp),score,(I+I.T)/2,P

    def delta(self, v, u):
        # Stable increment from posterior expectation of likelihood ratios.
        a,t,L,_,D0,P,Q,x = self.terms(v)[:8]
        A,_,L1,B1,_,_,_,y = self.terms(u)[:8]
        r = self.z @ x.T + np.log(self.w)
        post = np.exp(r-logsumexp(r,axis=1)[:,None])
        # Avoid subtracting nearly equal log probabilities at the last step.
        # L1-L0 = L0*(1-L1)*expm1(t1-t0). Compute the predictor
        # increment from parameter differences, without differencing products.
        da,db,dc,*du = (u-v).reshape(self.k,-1)
        dt = da*t - A*db
        if np.max(abs(dt)) <= .1:
            dp = dc*B1 + (du[0]*L1 if du else 0.) + D0*L*B1*np.expm1(dt)
            increments = np.hstack([np.log1p(dp/P),np.log1p(-dp/Q)])
        else:
            increments = y-x
        change = self.z @ increments.T
        val = self.f @ np.log1p((post*np.expm1(change)).sum(1))
        if self.map:
            a,b,c,*d = v.reshape(self.k,-1)
            A,B,C,*D = u.reshape(self.k,-1)
            diff = np.log1p((A-a)/a)
            val += (-diff*(1+2*(np.log(A)+np.log(a)))-(B-b)*(B+b)/8
                    +np.log1p((C-c)/c)+7*np.log1p((c-C)/(1-c))).sum()
            if d:
                val += (7*np.log1p((D[0]-d[0])/d[0])+np.log1p((d[0]-D[0])/(1-d[0]))).sum()
        return float(val)

    def residual(self, v, g):
        active = ((v == self.lo)&(g < 0)) | ((v == self.hi)&(g > 0))
        return np.where(active,0.,g)

    def polish(self, v, trace):
        for step in range(41):
            ll,lp,g,I,_ = self.value(v)
            r = self.residual(v,g)
            trace.append([ll,lp,float(max(abs(r)))])
            if max(abs(r)) <= 1e-7:
                return v
            if step == 40:
                break
            free = ~(((v==self.lo)&(g<0)) | ((v==self.hi)&(g>0)))
            direction = np.zeros_like(g)
            while free.any():
                A = I[np.ix_(free,free)]
                direction[:] = 0
                # Indefinite Newton model: use feasible projected gradient ascent.
                if np.linalg.eigvalsh(A)[0] <= 0:
                    direction[free] = g[free]/max(abs(g[free]))
                else:
                    direction[free] = np.linalg.solve(A,g[free])
                blocked = ((v==self.lo)&(direction<0)) | ((v==self.hi)&(direction>0))
                if not blocked.any():
                    break
                free[blocked] = False
            if g @ direction <= 0 or not free.any():
                raise ValueError("no ascent")
            bound = np.where(direction>0,self.hi,self.lo)
            dist = np.divide(bound-v,direction,out=np.full_like(v,np.inf),where=direction!=0)
            rate = min(1.,dist.min())
            for _ in range(50):
                trial = v + rate*direction
                trial[dist==rate] = bound[dist==rate]
                if (not self.map or (trial[2*self.j:3*self.j].min()>0 and
                    (self.k==3 or trial[3*self.j:].max()<1))) and self.delta(v,trial)>=0:
                    v = trial
                    break
                rate *= .5
            else:
                raise ValueError("backtracking")
        raise ValueError("step limit")

    def diagnostics(self, v, rec):
        ll,lp,g,I,P = self.value(v)
        n = self.f.sum()
        ev = np.linalg.eigvalsh(I)
        active = np.where(np.minimum(v-self.lo,self.hi-v)<=1e-6)[0]
        rec.update(center=v, LL=ll, prior=lp, KKT=max(abs(self.residual(v,g)))/n,
                   active=active, score=g, minimum=ev[0], AIC=2*(len(v)-ll),
                   BIC=len(v)*np.log(n)-2*ll, information=I)
        if ev[0]<=0 or rec["KKT"]>1e-5:
            raise ValueError("information or physical score")
        rec["condition"] = ev[-1]/ev[0]
        if rec["condition"]>1e8 or min(v-self.lo)<=1e-4 or min(self.hi-v)<=1e-4:
            raise ValueError("conditioning or wall")
        if self.k==4 and min(v[3*self.j:]-v[2*self.j:3*self.j])<=.05:
            raise ValueError("flatness")
        def jac(scale):
            cols=[]
            for i,h in enumerate(scale*np.maximum(1.,abs(v))):
                z = np.zeros_like(v)
                z[i]=h
                cols.append((self.value(v-z,False)-self.value(v+z,False))/(2*h))
            return np.array(cols).T
        A,B = jac(1e-4),jac(5e-5)
        den = np.sqrt(np.outer(I.diagonal(),I.diagonal()))
        rec.update(stability=np.max(abs(A-B)/den),identity=np.max(abs(I-(4*B-A)/3)/den))
        if not max(rec["stability"],rec["identity"])<=.001:
            raise ValueError("Richardson")
        V = np.linalg.solve(I,np.eye(len(v)))
        rec.update(covariance=V,SE=np.sqrt(V.diagonal()))
