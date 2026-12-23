"""Binary physical marginal likelihood/score; no estimator and no validation imports.

Port of the independently checked physical mathematics, vectorized over items
and compressed response patterns. Shared-slot aggregation is an incidence map.
"""
from functools import lru_cache
import hashlib
import numpy as np
from scipy.special import log_expit,logsumexp
from core.joint_dif_cache import exact_key,point_key

ACTIVITY_TOL = 1e-6
KKT_LIMIT = 1e-5
CONDITION_LIMIT = 1e8
STABILITY_LIMIT = .001


def readonly(a,dtype=None):
    a=np.ascontiguousarray(a,dtype=dtype)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


@lru_cache(maxsize=8)
def base_quadrature(n):
    if isinstance(n,bool) or not isinstance(n,(int,np.integer)) or n<2:
        raise ValueError('Invalid quadrature order')
    z,w=np.polynomial.hermite_e.hermegauss(int(n))
    return readonly(z),readonly(np.log(w))


def quadrature(scheme,n,mu,sd):
    if not np.isfinite([mu,sd]).all() or sd<=0:raise ValueError('Invalid latent point')
    z,lw=base_quadrature(n if scheme=='native' else 201)
    if scheme=='native':
        raw=lw-.5*((z-mu)/sd)**2-np.log(sd)+.5*z*z
        return z,raw-logsumexp(raw),z
    if scheme=='common':return mu+sd*z,lw-logsumexp(lw),z
    raise ValueError('Unknown physical objective')


def group_value_score(values,patterns,counts,model,scheme,n,reference=False):
    """Unconstrained group physical score; reference latent coordinates are absent."""
    K=3 if model=='3PL' else 4;J=patterns.shape[1]
    values=np.asarray(values,dtype=float)
    if values.size!=J*K+(0 if reference else 2):raise ValueError('Group coordinate dimension')
    pars=values[:J*K].reshape(J,K);a,b,c=pars[:,:3].T
    u=pars[:,3] if K==4 else np.ones(J)
    mu,sd=(0.,1.) if reference else values[-2:]
    if not np.isfinite(values).all() or np.any(c<0) or np.any(u>1) or np.any(c>=u):
        raise ValueError('Invalid physical probability point')
    th,lw,z=quadrature(scheme,n,float(mu),float(sd))
    eta=(th[:,None]-b)*a;lL=log_expit(eta);lQ=log_expit(-eta)
    with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
        lp1=np.logaddexp(np.log(c),np.log(u-c)+lL)
        lp0=np.logaddexp(np.log1p(-u),np.log(u-c)+lQ)
        # Two nonpositive sums avoid cancellation of huge log odds and intercepts.
        joint=patterns@lp1.T+(1-patterns)@lp0.T+lw
        ll=logsumexp(joint,axis=1);post=np.exp(joint-ll[:,None])*counts[:,None]
        obs1=post.T@patterns;obs0=post.T@(1-patterns);nk=post.sum(axis=0)
        h=(obs1*np.exp(lL+lQ-lp1)-obs0*np.exp(lL+lQ-lp0))*(u-c)
        ga=(h*(th[:,None]-b)).sum(axis=0);gb=-a*h.sum(axis=0)
        gc=(obs1*np.exp(lQ-lp1)-obs0*np.exp(lQ-lp0)).sum(axis=0)
        parts=[ga,gb,gc]
        if K==4:parts.append((obs1*np.exp(lL-lp1)-obs0*np.exp(lL-lp0)).sum(axis=0))
        grad=np.stack(parts,axis=1).ravel()
        if not reference:
            if scheme=='common':
                dt=(h*a).sum(axis=1);gm=dt.sum();gs=dt@z
            else:
                prior=np.exp(lw);hm=(th-mu)/sd**2;hs=(th-mu)**2/sd**3-1/sd
                gm=nk@(hm-prior@hm);gs=nk@(hs-prior@hs)
            grad=np.r_[grad,gm,gs]
        total=float(counts@ll)
    if not np.isfinite(total) or not np.isfinite(grad).all():raise ValueError('Nonfinite physical objective/score')
    return total,grad


class PhysicalLikelihood:
    """Actual physical point plus immutable consumed responses and equality maps."""
    def __init__(self,model,data,coefficients,scope,item_names,free_slopes,free_intercepts,n_quadpts=61):
        if model not in ('3PL','4PL'):raise ValueError('Only registered binary models')
        if isinstance(n_quadpts,bool) or not isinstance(n_quadpts,(int,np.integer)) or n_quadpts<2:
            raise ValueError('Quadrature order must be an integer')
        self.model=model;self.scope=tuple(scope);self.names=tuple(item_names);self.n_quadpts=int(n_quadpts)
        if len(self.names)!=12 or len(self.scope) not in (2,3) or len(set(self.scope))!=len(self.scope):
            raise ValueError('Unregistered item/group scope')
        if len(set(self.names))!=12:raise ValueError('Item identities are not unique')
        self.free_slopes=tuple(free_slopes);self.free_intercepts=tuple(free_intercepts)
        if not set(self.free_slopes+self.free_intercepts)<=set(self.names):raise ValueError('Unknown free item')
        K=3 if model=='3PL' else 4;keys=[];vals=[];bounds=[];maps=[];originals=[];patterns=[];counts=[];latent_sources=[]
        for gi,g in enumerate(self.scope):
            q=coefficients['reference'] if gi==0 and 'reference' in coefficients else coefficients[g]
            if len(q['items'])!=12 or not np.isfinite([q['mean'],q['var']]).all() or q['var']<=0:
                raise ValueError('Invalid coefficient/latent point')
            if gi==0 and (q['mean']!=0 or q['var']!=1):raise ValueError('Reference must be N(0,1)')
            latent_sources.append([float(q['mean']),float(q['var'])])
            y=np.asarray(data[g]);
            if y.ndim!=2 or y.shape[1]!=12 or not len(y) or not np.isfinite(y).all() or not np.isin(y,[0,1]).all():
                raise ValueError('Complete binary group data required')
            originals.append(readonly(y));pat,freq=np.unique(y.astype(np.int64),axis=0,return_counts=True)
            patterns.append(readonly(pat,float));counts.append(readonly(freq,float));ix=[]
            for j,item in enumerate(q['items']):
                if K==3 and 'upper' in item and (np.asarray(item['upper']).size!=1 or float(np.asarray(item['upper']).item())!=1):
                    raise ValueError('3PL upper asymptote must remain fixed at one')
                for name,field,box in [('a','discrimination',(.1,5)),('b','difficulty',(-6,6)),('c','guessing',(0,.5))]+([('u','upper',(.5,1))] if K==4 else []):
                    if field not in item or np.asarray(item[field]).size!=1:raise ValueError('Scalar physical parameter required')
                    value=float(np.asarray(item[field]).item());label=g if (name=='a' and self.names[j] in self.free_slopes or name=='b' and self.names[j] in self.free_intercepts) else '*'
                    key=(name,j,label,0)
                    if key in keys:
                        index=keys.index(key)
                        if vals[index]!=value:raise ValueError('Physical equality map violated')
                    else:index=len(keys);keys.append(key);vals.append(value);bounds.append(box)
                    ix.append(index)
            if gi:
                for name,value,box in [('mu',float(q['mean']),(-np.inf,np.inf)),('sd',float(np.sqrt(q['var'])),(0,np.inf))]:
                    ix.append(len(keys));keys.append((name,g));vals.append(value);bounds.append(box)
            maps.append(readonly(ix,np.int64))
        self.keys=tuple(keys);self.x=readonly(vals,float);self.bounds=readonly(bounds,float)
        self.maps=tuple(maps);self.originals=tuple(originals);self.patterns=tuple(patterns);self.counts=tuple(counts)
        self.latent_sources=readonly(latent_sources,float)
        self.n=sum(len(y) for y in originals);self.n_parameters=len(keys)

    def value_score(self,x=None,scheme='native'):
        x=self.x if x is None else np.asarray(x,dtype=float)
        if x.shape!=self.x.shape:raise ValueError('Physical vector dimension differs')
        total=0.;grad=np.zeros(len(x))
        for gi,ix in enumerate(self.maps):
            ll,g=group_value_score(x[ix],self.patterns[gi],self.counts[gi],self.model,scheme,self.n_quadpts,gi==0)
            total+=ll;np.add.at(grad,ix,g)
        return float(total),grad

    def feasible(self,x=None):
        x=self.x if x is None else np.asarray(x)
        if x.shape!=self.x.shape or not np.isfinite(x).all() or np.any(x<self.bounds[:,0]) or np.any(x>self.bounds[:,1]):return False
        if any(k[0]=='sd' and x[i]<=0 for i,k in enumerate(self.keys)):return False
        if self.model=='4PL':
            for j in range(12):
                if x[self.keys.index(('c',j,'*',0))]>=x[self.keys.index(('u',j,'*',0))]:return False
        return True

    def boundary_diagnostics(self,x=None):
        x=self.x if x is None else np.asarray(x);walls=[];faces=[]
        for i,k in enumerate(self.keys):
            v=x[i];name=k[0]
            if name=='sd' and v*v<=2e-6:walls.append((i,'covariance_ridge'))
            if name in ('a','b') and min(abs(v-self.bounds[i,0]),abs(v-self.bounds[i,1]))<=ACTIVITY_TOL:walls.append((i,name))
            if name=='c':
                if abs(v-.5)<=ACTIVITY_TOL:walls.append((i,'g=.5'))
                if abs(v)<=ACTIVITY_TOL:faces.append((i,'g=0'))
            if name=='u':
                if abs(v-.5)<=ACTIVITY_TOL:walls.append((i,'u=.5'))
                if abs(v-1)<=ACTIVITY_TOL:faces.append((i,'u=1'))
        return dict(feasible=self.feasible(x),computational_walls=walls,genuine_faces=faces)

    def kkt(self,x=None,scheme='native'):
        x=self.x if x is None else np.asarray(x)
        if not self.feasible(x):raise ValueError('Infeasible physical point')
        ll,score=self.value_score(x,scheme)
        return dict(loglik=ll,score=readonly(score),**physical_kkt(x,score,self.bounds,self.n))

    def quadrature_arrays(self,x=None,scheme='native'):
        x=self.x if x is None else np.asarray(x);out=[]
        for gi,ix in enumerate(self.maps):
            mu,sd=(0.,1.) if gi==0 else x[ix[-2:]]
            th,lw,_=quadrature(scheme,self.n_quadpts,float(mu),float(sd))
            out.append((readonly(th),readonly(np.exp(lw)),readonly(lw)))
        return tuple(out)


def physical_kkt(x,score,bounds,n,*,scale='physical'):
    if scale!='physical':raise ValueError('Transformed scores cannot be physical KKT')
    x=np.asarray(x);score=np.asarray(score);bounds=np.asarray(bounds)
    if n<=0 or x.ndim!=1 or score.shape!=x.shape or bounds.shape!=(len(x),2) or not np.isfinite(score).all():
        raise ValueError('Incomplete physical KKT')
    if not np.isfinite(x).all() or np.any(x<bounds[:,0]) or np.any(x>bounds[:,1]):raise ValueError('Infeasible KKT point')
    lower=np.abs(x-bounds[:,0])<=ACTIVITY_TOL;upper=np.abs(bounds[:,1]-x)<=ACTIVITY_TOL
    residual=np.where(lower,np.maximum(score,0),np.where(upper,np.minimum(score,0),score))
    return dict(kkt_physical_per_person=float(np.max(np.abs(residual))/n),projected_score=readonly(residual),score_scale=scale)


def coefficients_from_fit(fit):
    """Read actual public mirt results; no estimator or mutation."""
    return {g:dict(mean=float(fit.latent_distributions[i].mean[0]),var=float(fit.latent_distributions[i].cov[0,0]),
                   items=[{k:np.atleast_1d(v).tolist() for k,v in fit.model.get_group_model(i).get_item_parameters(j).items()}
                          for j in range(fit.model.get_group_model(i).n_items)])
            for i,g in enumerate(fit.group_labels)}


class GroupStencilKernel:
    """Exact batched score evaluations; item-only perturbations reuse base log traces.

    No derivative direction is omitted. Batching bounds the transient posterior
    tensor; eight evaluations are processed at once, not a full Hessian tensor.
    """
    def __init__(self,values,patterns,counts,model,scheme,n,reference,*,reuse=True):
        self.reuse=reuse
        self.x=readonly(values);self.y=patterns;self.freq=counts;self.model=model;self.scheme=scheme;self.n=n;self.reference=reference
        self.K=3 if model=='3PL' else 4;self.J=patterns.shape[1]
        self.onehot=np.concatenate([1-patterns,patterns],axis=1)
        pars=values[:self.J*self.K].reshape(self.J,self.K);a,b,c=pars[:,:3].T;u=pars[:,3] if self.K==4 else np.ones(self.J)
        mu,sd=(0.,1.) if reference else values[-2:]
        self.th,self.lw,self.z=quadrature(scheme,n,float(mu),float(sd))
        self.lL=log_expit((self.th[:,None]-b)*a);self.lQ=log_expit(-(self.th[:,None]-b)*a)
        with np.errstate(divide='ignore'):
            self.lp1=np.logaddexp(np.log(c),np.log(u-c)+self.lL);self.lp0=np.logaddexp(np.log1p(-u),np.log(u-c)+self.lQ)
        self.joint=patterns@self.lp1.T+(1-patterns)@self.lp0.T+self.lw
        self.factors=self.score_factors(self.lL,self.lQ,self.lp1,self.lp0)

    def score_factors(self,L,Q,p1,p0):
        """Exact unchanged node derivatives, not a Hessian approximation."""
        return [np.exp(L+Q-p1),np.exp(L+Q-p0),np.exp(Q-p1),np.exp(Q-p0)]+(
            [np.exp(L-p1),np.exp(L-p0)] if self.K==4 else [])

    def __call__(self,v):
        return group_value_score(v,self.y,self.freq,self.model,self.scheme,self.n,self.reference)

    def many(self,points):
        gradients=[]
        for start in range(0,len(points),8):
            x=np.asarray(points[start:start+8]);B=len(x);Q=len(self.th);J=self.J;K=self.K
            if not np.isfinite(x).all():raise ValueError('Nonfinite physical stencil')
            pars=x[:,:J*K].reshape(B,J,K);a,b,c=pars[:,:,:3].transpose(2,0,1);u=pars[:,:,3] if K==4 else np.ones((B,J))
            if np.any(c<0) or np.any(u>1) or np.any(c>=u):raise ValueError('Infeasible asymptote stencil')
            mu,sd=(np.zeros(B),np.ones(B)) if self.reference else x[:,-2:].T
            if np.any(sd<=0):raise ValueError('Invalid latent stencil')
            changed=x!=self.x;item_only=bool(np.all(changed.sum(axis=1)<=1) and not np.any(changed[:,J*K:]))
            with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
                if item_only:
                    j=changed.argmax(axis=1)//K;idx=np.arange(B)
                    eta=(self.th[None,:]-b[idx,j,None])*a[idx,j,None]
                    L=log_expit(eta);F=log_expit(-eta)
                    lp1new=np.logaddexp(np.log(c[idx,j,None]),np.log(u[idx,j,None]-c[idx,j,None])+L)
                    lp0new=np.logaddexp(np.log1p(-u[idx,j,None]),np.log(u[idx,j,None]-c[idx,j,None])+F)
                    joint=self.joint[None,:,:]+self.y[:,j].T[:,:,None]*(lp1new-self.lp1[:,j].T)[:,None,:]+(1-self.y[:,j].T[:,:,None])*(lp0new-self.lp0[:,j].T)[:,None,:]
                    if self.reuse:
                        factors=[np.broadcast_to(f,(B,Q,J)).copy() for f in self.factors]
                        for f,new in zip(factors,self.score_factors(L,F,lp1new,lp0new)):f[idx,:,j]=new
                    else:
                        lL=np.broadcast_to(self.lL,(B,Q,J)).copy();lQ=np.broadcast_to(self.lQ,(B,Q,J)).copy()
                        lp1=np.broadcast_to(self.lp1,(B,Q,J)).copy();lp0=np.broadcast_to(self.lp0,(B,Q,J)).copy()
                        lL[idx,:,j]=L;lQ[idx,:,j]=F;lp1[idx,:,j]=lp1new;lp0[idx,:,j]=lp0new
                        factors=self.score_factors(lL,lQ,lp1,lp0)
                    th=np.broadcast_to(self.th,(B,Q));lw=np.broadcast_to(self.lw,(B,Q));z=self.z
                else:
                    z,base=base_quadrature(self.n if self.scheme=='native' else 201)
                    if self.scheme=='native':
                        th=np.broadcast_to(z,(B,Q));lw=base[None,:]-.5*((th-mu[:,None])/sd[:,None])**2-np.log(sd[:,None])+.5*th*th;lw-=logsumexp(lw,axis=1)[:,None]
                    else:th=mu[:,None]+sd[:,None]*z;lw=np.broadcast_to(base-logsumexp(base),(B,Q))
                    eta=(th[:,:,None]-b[:,None,:])*a[:,None,:];lL=log_expit(eta);lQ=log_expit(-eta)
                    lp1=np.logaddexp(np.log(c[:,None,:]),np.log((u-c)[:,None,:])+lL);lp0=np.logaddexp(np.log1p(-u[:,None,:]),np.log((u-c)[:,None,:])+lQ)
                    joint=self.y[None,:,:]@lp1.transpose(0,2,1)+(1-self.y)[None,:,:]@lp0.transpose(0,2,1)+lw[:,None,:]
                    factors=self.score_factors(lL,lQ,lp1,lp0)
                ll=logsumexp(joint,axis=2);post=np.exp(joint-ll[:,:,None])*self.freq[None,:,None]
                obs=post.transpose(0,2,1)@self.onehot;obs0,obs1=obs[:,:,:J],obs[:,:,J:];nk=post.sum(axis=1)
                h=(obs1*factors[0]-obs0*factors[1])*(u-c)[:,None,:]
                components=[(h*(th[:,:,None]-b[:,None,:])).sum(axis=1),-a*h.sum(axis=1),
                            (obs1*factors[2]-obs0*factors[3]).sum(axis=1)]
                if K==4:components.append((obs1*factors[4]-obs0*factors[5]).sum(axis=1))
                grad=np.stack(components,axis=2).reshape(B,J*K)
                if not self.reference:
                    if self.scheme=='common':dt=(h*a[:,None,:]).sum(axis=2);gm=dt.sum(axis=1);gs=dt@z
                    else:
                        prior=np.exp(lw);hm=(th-mu[:,None])/sd[:,None]**2;hs=(th-mu[:,None])**2/sd[:,None]**3-1/sd[:,None]
                        gm=(nk*(hm-(prior*hm).sum(axis=1)[:,None])).sum(axis=1);gs=(nk*(hs-(prior*hs).sum(axis=1)[:,None])).sum(axis=1)
                    grad=np.concatenate([grad,gm[:,None],gs[:,None]],axis=1)
            if not np.isfinite(grad).all():raise ValueError('Nonfinite batched physical score')
            gradients.extend(grad)
        return np.asarray(gradients)


def finite_information(fun,x,bounds):
    """Both registered full physical stencils, retaining genuine face directions."""
    x=np.asarray(x);bounds=np.asarray(bounds);mats=[];saved={};plans=[];points={}
    # First enumerate both *unchanged* feasible stencils, deduplicating exact
    # repeated evaluations (not coordinates) before optional bounded batching.
    for step in (1e-4,5e-5):
        columns=[]
        for i in range(len(x)):
            lo,hi=bounds[i];h=step*max(1.,abs(x[i]));left=x[i]-lo;right=hi-x[i]
            lower=left<=ACTIVITY_TOL;upper=right<=ACTIVITY_TOL
            if lower and upper:raise ValueError('No full physical tangent stencil')
            if lower or upper:
                direction=1 if lower else -1;h=min(h,(right if lower else left)/3)
                a=x.copy();b=x.copy();a[i]+=direction*h;b[i]+=direction*2*h
                if h<=0 or a[i]==x[i] or b[i]==a[i]:raise ValueError('Nonrepresentable physical stencil')
                terms=[(x,3*direction/(2*h)),(a,-4*direction/(2*h)),(b,direction/(2*h))]
            else:
                h=min(h,.5*left,.5*right);a=x.copy();b=x.copy();a[i]+=h;b[i]-=h
                if h<=0 or a[i]==x[i] or b[i]==x[i]:raise ValueError('Nonrepresentable physical stencil')
                terms=[(a,-1/(2*h)),(b,1/(2*h))]
            columns.append((tuple(y.tobytes() for y,_ in terms),h,direction if (lower or upper) else 0))
            for y,_ in terms:points.setdefault(y.tobytes(),y)
        plans.append(columns)
    if hasattr(fun,'many'):
        gradients=fun.many(list(points.values()))
        saved=dict(zip(points,gradients))
    else:saved={key:fun(y)[1] for key,y in points.items()}
    for columns in plans:
        parts=[]
        for keys,h,direction in columns:
            if direction:
                z,a,b=(saved[key] for key in keys);parts.append(-direction*(-3*z+4*a-b)/(2*h))
            else:
                a,b=(saved[key] for key in keys);parts.append(-(a-b)/(2*h))
        H=np.column_stack(parts)
        if not np.isfinite(H).all():raise ValueError('Nonfinite physical information')
        mats.append(readonly((H+H.T)/2))
    return tuple(mats)



def information_metrics(matrices):
    A,B=matrices
    if A.shape!=B.shape or B.ndim!=2 or B.shape[0]!=B.shape[1] or not np.isfinite([A,B]).all():
        raise ValueError('Invalid information matrices')
    coarse=np.linalg.eigvalsh(A);fine=np.linalg.eigvalsh(B)
    coarse_low=float(coarse[0]);fine_low=float(fine[0])
    coarse_condition=float(coarse[-1]/coarse_low) if coarse_low>0 else None
    fine_condition=float(fine[-1]/fine_low) if fine_low>0 else None
    diag=np.diag(B)
    # Keep the registered fine-stencil summaries; independently require both
    # complete physical stencils to be positive definite and conditioned.
    stability=float(np.max(np.abs(A-B)/np.sqrt(np.outer(diag,diag)))) if np.all(diag>0) else None
    return dict(lambda_min=fine_low,condition=fine_condition,
                lambda_min_coarse=coarse_low,condition_coarse=coarse_condition,
                stability=stability,
                regular=bool(coarse_low>0 and coarse_condition is not None and coarse_condition<=CONDITION_LIMIT and
                             fine_low>0 and fine_condition is not None and fine_condition<=CONDITION_LIMIT and
                             stability is not None and stability<=STABILITY_LIMIT))


class InformationSession:
    """Same-call exact reuse of independent-group derivatives, never old receipts.

    For incidence maps S_g, I_joint=sum S_g' I_g S_g. Thus group derivatives
    at H0 also give H1 information at embedded H0 without extra differentiation.
    Group blocks need not be identifiable alone; only identified joint/profiled
    blocks are tested. No coordinate or cross-information block is dropped.
    """
    def __init__(self,call_id,*,identity=None,reuse=True):
        if not isinstance(call_id,str) or not call_id:raise ValueError('Same-call identity required')
        self.call_id=call_id;self.identity=exact_key(identity);self.reuse=reuse;self._groups={};self._full={}

    def group_blocks(self,point,scheme,x=None):
        x=point.x if x is None else np.asarray(x);out=[]
        if not point.feasible(x):raise ValueError('Infeasible information point')
        for gi,ix in enumerate(point.maps):
            values=x[ix]
            mu,sd=(0.,1.) if gi==0 else values[-2:]
            key=(self.call_id,self.identity,exact_key(dict(hypothesis='UNCONSTRAINED_GROUP_DERIVATIVE',model=point.model,
                scheme=scheme,n_quadpts=point.n_quadpts,reference=gi==0,data=point.originals[gi],
                patterns=point.patterns[gi],counts=point.counts[gi],point=values,bounds=point.bounds[ix],
                quadrature=quadrature(scheme,point.n_quadpts,float(mu),float(sd)))))
            if not self.reuse or key not in self._groups:
                fn=GroupStencilKernel(values,point.patterns[gi],point.counts[gi],point.model,scheme,point.n_quadpts,gi==0,reuse=self.reuse)
                self._groups[key]=finite_information(fn,values,point.bounds[ix])
            out.append(self._groups[key])
        return tuple(out)

    @staticmethod
    def assemble(point,blocks):
        if len(blocks)!=len(point.scope):raise ValueError('Group information roster differs')
        result=[]
        for step in range(2):
            full=np.zeros((point.n_parameters,point.n_parameters))
            for ix,group in zip(point.maps,blocks):
                H=group[step]
                if H.shape!=(len(ix),len(ix)):raise ValueError('Group derivative dimension differs')
                np.add.at(full,(ix[:,None],ix[None,:]),H)
            result.append(readonly((full+full.T)/2))
        return tuple(result)

    def information(self,point,scheme='native'):
        key=(self.call_id,self.identity,'FULL_PHYSICAL_POINT',scheme,point_key(point))
        if not self.reuse or key not in self._full:self._full[key]=self.assemble(point,self.group_blocks(point,scheme))
        return self._full[key]


def embedded_h0_chart(h0,h1,family,item):
    """Linear H1 contrast chart: x_focus=delta_focus+x_reference."""
    if h0.model!=h1.model or h0.scope!=h1.scope or h0.names!=h1.names or h0.n_quadpts!=h1.n_quadpts:
        raise ValueError('H0/H1 settings mismatch')
    if any(a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes() for a,b in zip(h0.originals,h1.originals)):
        raise ValueError('H0/H1 response/group order mismatch')
    S=set(h1.free_intercepts);T=S-{item}
    if family not in ('Omnibus','Uniform','Nonuniform') or len(S)!=2 or item not in S:
        raise ValueError('Unregistered contrast')
    if (set(h1.free_slopes)!=(set() if family=='Uniform' else S) or
        set(h0.free_slopes)!=(set() if family=='Uniform' else T) or
        set(h0.free_intercepts)!=(S if family=='Nonuniform' else T)):
        raise ValueError('H0/H1 equality maps do not describe this contrast')
    embedded=[]
    for key in h1.keys:
        old=key if key in h0.keys else (key[0],key[1],'*',key[3])
        embedded.append(h0.x[h0.keys.index(old)])
    embedded=readonly(embedded)
    tested=('a','b') if family=='Omnibus' else ('b',) if family=='Uniform' else ('a',)
    j=h1.names.index(item)
    delta=[i for i,k in enumerate(h1.keys) if k[0] in tested and k[1]==j and k[2] in h1.scope[1:]]
    gamma=[i for i,k in enumerate(h1.keys) if k[0] in ('c','u')]
    phi=[i for i in range(h1.n_parameters) if i not in delta+gamma]
    d=h1.n_parameters-h0.n_parameters;m=12 if h1.model=='3PL' else 24
    expected_d=(len(h1.scope)-1)*len(tested)
    expected_phi={('Omnibus',3):32,('Uniform',3):30,('Nonuniform',3):34,
                  ('Omnibus',2):28,('Uniform',2):27,('Nonuniform',2):29}[family,len(h1.scope)]
    if d!=expected_d or len(delta)!=d or len(gamma)!=m or len(phi)!=expected_phi:
        raise ValueError('Registered profiling dimension differs')
    order=delta+gamma+phi;transform=np.eye(h1.n_parameters)[:,order]
    for i in delta:
        key=h1.keys[i];base=h1.keys.index((key[0],j,h1.scope[0],key[3]))
        transform[i,order.index(base)]=1.
    if np.linalg.matrix_rank(transform)!=h1.n_parameters:raise ValueError('Profiling chart not full rank')
    return dict(embedded=embedded,transform=readonly(transform),order=tuple(order),delta=tuple(delta),gamma=tuple(gamma),phi=tuple(phi),d=d,m=m,residual_dimension=d+m)


def efficient_residual(matrices,chart,*,scope='H1_PHYSICAL_AT_EMBEDDED_H0'):
    if scope!='H1_PHYSICAL_AT_EMBEDDED_H0':raise ValueError('Observed information scope is not embedded-H0 residual information')
    T=chart['transform'];p=chart['residual_dimension'];N=len(chart['order'])
    if p!=chart['d']+chart['m'] or p>=N or T.shape!=(N,N) or len(chart['gamma'])!=chart['m']:
        raise ValueError('Residual/profiling dimension differs')
    out=[]
    for I in matrices:
        if I.shape!=(N,N) or not np.isfinite(I).all():raise ValueError('Full physical information required')
        J=T.T@I@T;P=J[p:,p:];e=np.linalg.eigvalsh(P)
        if e[0]<=0 or e[-1]/e[0]>CONDITION_LIMIT:raise ValueError('Singular/indefinite/ill-conditioned nuisance information')
        S=J[:p,:p]-J[:p,p:]@np.linalg.solve(P,J[p:,:p])
        out.append(readonly((S+S.T)/2))
    metrics=information_metrics(out)
    return dict(matrices=tuple(out),metrics=metrics,scope='EFFICIENT_RESIDUAL_AT_EMBEDDED_H0',dimension=p)
