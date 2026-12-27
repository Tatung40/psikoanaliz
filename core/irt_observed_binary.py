"""Common observed-data engine for binary 1PL(fixed/common a), 2PL, 3PL, 4PL; ML/MAP; any N, J and missing pattern."""
import numpy as np
from scipy.special import expit,logsumexp
BOX=np.array([[.1,5.],[-6.,6.],[0.,.5],[.5,1.]])
NATURAL=np.array([[0.,np.inf],[-np.inf,np.inf],[0.,1.],[0.,1.]])   # the model's own space, used only on request
def layout(case,J):
    e=np.arange(J)
    if case=="1PL_fixed":return np.array([e*0-1,e,e*0-1,e*0-1])
    if case=="1PL_common":return np.array([e*0,1+e,e*0-1,e*0-1])
    k={"2PL":2,"3PL":3,"4PL":4}[case];return np.array([e+h*J if h<k else e*0-1 for h in range(4)])
def expand(v,ix):
    p=np.stack([np.ones(ix.shape[1]),np.zeros(ix.shape[1]),np.zeros(ix.shape[1]),np.ones(ix.shape[1])])
    return np.where(ix>=0,np.asarray(v)[np.maximum(ix,0)],p)
def prior(case,p):
    """Production priors: fixed a: b~N(0,2); common/2PL: a~LN(0,.5) on every item; 3PL/4PL: all default priors."""
    a,b,c,d=p;f=np.zeros_like(p);g=np.zeros_like(p);h=np.zeros_like(p);L=np.log
    if case!="1PL_fixed":f[0]=-L(a)-L(.5*np.sqrt(2*np.pi))-2*L(a)**2;g[0]=-1/a-4*L(a)/a;h[0]=1/a**2-4*(1-L(a))/a**2
    if case in("1PL_fixed","3PL","4PL"):f[1]=-b*b/8-L(2*np.sqrt(2*np.pi));g[1]=-b/4;h[1]=-.25
    if case in("3PL","4PL"):f[2]=L(72.)+L(c)+7*L(1-c);g[2]=1/c-7/(1-c);h[2]=-1/c**2-7/(1-c)**2
    if case=="4PL":f[3]=L(72.)+7*L(d)+L(1-d);g[3]=7/d-1/(1-d);h[3]=-7/d**2-1/(1-d)**2
    return f,g,h
class Engine:
    def __init__(s,x,case,estimation,nodes=61):
        x=np.asarray(x,float)
        if (x.ndim!=2 or min(x.shape)<1 or np.isinf(x).any() or not np.isin(x[np.isfinite(x)],[0,1]).all()
            or np.isnan(x).all(0).any() or estimation not in ("ML","MAP") or nodes not in (61,241)):
            raise ValueError("Invalid observed response chart")
        s.limits=BOX
        y,s.f=np.unique(np.where(np.isfinite(x),x,-1),axis=0,return_counts=True)
        s.O=(y>=0).astype(float);s.Y=np.where(y>0,1.,0.);s.N=len(x);s.J=x.shape[1];s.case=case;s.map=estimation=="MAP";s.ix=layout(case,s.J);s.m=int(s.ix.max())+1
        q,w=np.polynomial.hermite.hermgauss(nodes);s.q=q*2**.5;s.lw=np.log(w/np.pi**.5);s.kind=np.empty(s.m,int)
        for h in range(4):s.kind[s.ix[h][s.ix[h]>=0]]=h
    def trapezoid(s,step):
        """Trapezoidal rule on [-9, 9]. Its error is proved by quadrature_error; the likelihood is otherwise the same."""
        s.q=np.arange(-9.,9.+step/2,step);s.lw=-s.q**2/2-.5*np.log(2*np.pi)+np.log(step);s.step=step;return s
    def quadrature_error(s,v):
        """Proved bound on |log L_h - log L|. For |Im t| <= w = pi/(2 max a), |P| <= c+d and |Q| <= 2-c-d, so a pattern's
        marginal is wrong by at most 2 prod max(c+d,2-c-d) exp(w^2/2)/(exp(2 pi w/h)-1) plus the normal tails."""
        a,b,c,d=expand(v,s.ix);w=np.pi/(2*max(a.max(),.5));t=s.q[:,None]-b;D=d-c
        with np.errstate(divide="ignore"):lp,lq=np.log(c+D*expit(a*t)),np.log((1-d)+D*expit(-a*t))
        m=logsumexp(s.Y@lp.T+(s.O-s.Y)@lq.T+s.lw,axis=1);growth=(s.O*np.log(np.maximum(c+d,2-c-d))).sum(1)
        strip=2*np.pi*w/s.step;strip+=np.log(-np.expm1(-strip))    # log(exp(x)-1), the factor of the bound; exp(-x) alone is smaller
        e=np.exp(np.logaddexp(np.log(2)+growth+w*w/2-strip,np.log(4)-(9-s.step)**2/2)-m)
        return float(s.f@(-np.log1p(-e))) if (e<1).all() else np.inf
    def add(s,g):
        o=np.zeros(s.m);k=s.ix>=0;np.add.at(o,s.ix[k],g[k]);return o
    def __call__(s,v,info=False):
        p=expand(v,s.ix);a,b,c,d=p;t=s.q[:,None]-b;F=expit(a*t);G1=expit(-a*t);D=d-c
        P=c+D*F;Q=(1-d)+D*G1                                      # both tails directly: no 1-P cancellation
        if not (np.isfinite(p).all() and (P>0).all() and (Q>0).all() and (D>0).all()):
            raise ValueError("Invalid binary probability")
        z=s.Y@np.log(P).T+(s.O-s.Y)@np.log(Q).T+s.lw
        n=logsumexp(z,axis=1);W=np.exp(z-n[:,None]);wf=s.f[:,None]*W;ll=float(s.f@n);R1=wf.T@s.Y;R0=wf.T@(s.O-s.Y)
        g=F*G1;dP=np.stack([D*g*t,-D*g*a,G1,F]);u1=1/P;u0=1/Q;r=R1*u1-R0*u0
        gr=s.add((r*dP).sum(1));o=ll
        if s.map:f,gp,hp=prior(s.case,p);o+=float(f.sum());gr=gr+s.add(gp)
        if not info:return ll,o,gr
        h=g*(G1-F);zz=np.zeros_like(g);H=[[D*h*t*t,-D*(a*h*t+g),-g*t,g*t],[None,D*h*a*a,a*g,-a*g],[None,None,zz,zz],[None,None,None,zz]]
        cv=R1*u1**2+R0*u0**2;E=np.zeros((s.m,s.m))
        for i in range(4):
            for j in range(i,4):
                e=(cv*dP[i]*dP[j]-r*H[i][j]).sum(0)-(hp[i]if s.map and i==j else 0)
                for l in range(s.J):
                    A,B=s.ix[i,l],s.ix[j,l]
                    if A>=0 and B>=0:
                        E[A,B]+=e[l]
                        if i!=j:E[B,A]+=e[l]
        M=np.zeros((s.m,s.m));T=np.zeros((s.m,2*s.J,len(s.q)))      # score of free parameter = sum over (item, response) columns
        for i in range(4):
            for l in range(s.J):
                if s.ix[i,l]>=0:T[s.ix[i,l],2*l]+=dP[i][:,l]*u1[:,l];T[s.ix[i,l],2*l+1]-=dP[i][:,l]*u0[:,l]
        X=np.empty((len(s.f),2*s.J));X[:,::2]=s.Y;X[:,1::2]=s.O-s.Y;mean=np.zeros((len(s.f),s.m))
        for k in range(len(s.q)):
            S=X@T[:,:,k].T;mean+=W[:,[k]]*S;M+=S.T@(wf[:,[k]]*S)
        I=E-(M-mean.T@(s.f[:,None]*mean));return ll,o,gr,(I+I.T)/2

VERSION = "observed-binary-newton-louis-v1"
NATURAL_VERSION = VERSION+"+natural-space-1"         # separate label: outside the limits there is no coverage evidence
SETTINGS = dict(max_iter=500,tol=1e-4,n_quadpts=61)
MASKED = {("1PL_common","ML"),("2PL","ML"),("3PL","MAP"),("4PL","MAP"),
          ("1PL_fixed","ML"),("1PL_fixed","MAP"),("1PL_common","MAP"),("2PL","MAP"),("3PL","ML")}
COMPLETE = {("2PL","ML"),("3PL","MAP"),("4PL","MAP"),("2PL","MAP"),("3PL","ML")}
NATURAL_REFUSAL = "Kütüphanenin arama sınırları dışında da doğrulanabilir bir ML çözümü bulunamadı; sonuç üretilmedi."
TRAPEZOID_VERSION = NATURAL_VERSION+"+trapezoid-1"    # separate label: same likelihood, proved integration error instead of GH61
TRAPEZOID_LIMIT = 1e-8                               # largest proved error of the total log likelihood
NODES_REFUSAL = "Çözüm daha ince integral düğümleriyle doğrulanmadı; sonuç üretilmedi."
REFUSAL = "Gözlenen veri durağanlık/bilgi kapısı geçmedi; sonuç üretilmedi."


def vector(model,case):
    params=model.parameters
    if case=="1PL_common" and not np.all(np.asarray(params["discrimination"])==params["discrimination"][0]):
        raise ValueError(REFUSAL)
    fields = ["discrimination","difficulty","guessing","upper"]
    ix = layout(case,len(params["difficulty"]))
    v=np.empty(ix.max()+1)
    for i,name in enumerate(fields):
        if ix[i,0]>=0:
            v[ix[i]]=params[name]
    return v


def audit(e, v):
    """Only the exact returned point. No optimizer, covariance repair or active-set inference."""
    lo,hi=e.limits[e.kind].T
    if (v.shape!=(e.m,) or not np.isfinite(v).all() or (v<=lo+1e-4).any() or (v>=hi-1e-4).any()):
        raise ValueError(REFUSAL)
    if e.case=="4PL" and np.min(v[-e.J:]-v[-2*e.J:-e.J])<=.05:
        raise ValueError(REFUSAL)
    ll,obj,g,I=e(v,True)
    score=float(np.max(abs(g))/e.N)
    if not np.isfinite([ll,obj,score]).all() or score>1e-9 or not np.isfinite(I).all() or np.min(np.diag(I))<=0:
        raise ValueError(REFUSAL)
    scale=np.sqrt(np.diag(I))
    den=np.outer(scale,scale)
    ev=np.linalg.eigvalsh(I)
    scaled=np.linalg.eigvalsh(I/den)
    if min(ev[0],scaled[0])<=0 or max(ev[-1]/ev[0],scaled[-1]/scaled[0])>1e8:
        raise ValueError(REFUSAL)
    mats=[]
    for step in (1e-4,5e-5):
        H=np.empty_like(I)
        for i,h in enumerate(step*np.maximum(1.,abs(v))):
            delta=np.zeros_like(v)
            delta[i]=h
            H[:,i]=(e(v-delta)[2]-e(v+delta)[2])/(2*h)
        mats.append(H)
    stability=float(np.max(abs(mats[0]-mats[1])/den))
    identity=float(np.max(abs(I-(4*mats[1]-mats[0])/3)/den))
    if not (stability<=.001 and identity<=.001):
        raise ValueError(REFUSAL)
    cov=np.linalg.inv(I)
    if not np.isfinite(cov).all() or np.min(np.diag(cov))<=0:
        raise ValueError(REFUSAL)
    return dict(logLik=ll,objective=obj,score=score,condition=float(ev[-1]/ev[0]),
                stability=stability,identity=identity,covariance=cov)


def solve(e,start):
    """Monotone joint Newton. Reject nonpositive systems and noninterior endpoints."""
    v=start.copy()
    lo,hi=e.limits[e.kind].T
    margin=np.where(e.map & (e.kind>1),1e-4,0.)
    lo,hi=lo+margin,hi-margin
    if not np.isfinite(v).all() or (v<lo).any() or (v>hi).any():
        raise ValueError(REFUSAL)
    for step in range(26):
        _,obj,g,I=e(v,True)
        if np.max(abs(g))/e.N<=1e-9:
            return v,step
        if step==25:
            break
        np.linalg.cholesky(I)
        direction=np.linalg.solve(I,g)
        for power in range(27):
            trial=v+direction*(.5**power)
            if (trial>=lo).all() and (trial<=hi).all() and e(trial)[1]>=obj:
                v=trial
                break
        else:
            # Below floating-point resolution the objective cannot rank two points. Only here, after every halving
            # failed, let the exact score decide on the full Newton step. Successful paths are unchanged.
            trial=v+direction
            if not ((trial>=lo).all() and (trial<=hi).all()):
                break
            _,new,score=e(trial)
            if not (abs(new-obj)<=64*np.finfo(float).eps*max(1.,abs(obj)) and np.max(abs(score))<=.5*np.max(abs(g))):
                break
            v=trial
    raise ValueError(REFUSAL)

def solve_3pl_ml(e,start):
    """3PL ML: c=0 belongs to the parameter space, so its maximum may be a constrained point with c_j=0."""
    from core.irt_joint_newton import NotSolved, ascend
    lo,hi=e.limits[e.kind].T
    def evaluate(v,information):
        with np.errstate(over="ignore",invalid="ignore"):     # a runaway slope ends as a refusal, not as a warning
            r=e(v,information)
        return r[1:] if information else r[1:3]
    try:
        return ascend(evaluate,start,e.N,lo,hi,closed=e.kind==2)
    except NotSolved as error:
        raise ValueError(NATURAL_REFUSAL if e.limits is NATURAL else REFUSAL if error.code=="STALL" else
            "Eğim, güçlük veya tahmin parametresi aralığın yapay sınırında; iç nokta çözümü yok, sonuç üretilmedi.") from None


def confirm(e,x,v,active):
    """Outside the library's limits: same maximum from a neutral start, and a GH61 solution that finer nodes repeat."""
    share=np.nanmean(np.asarray(x,float),axis=0)
    neutral=np.r_[np.ones(e.J),-np.log(share/(1-share)),np.full(e.J if e.case=="3PL" else 0,.15)]
    again,_,other=solve_3pl_ml(e,neutral)
    if not np.array_equal(other,active) or not np.max(abs(again-v))<=1e-3:
        raise ValueError(NATURAL_REFUSAL)
    fine=Engine(x,e.case,"ML",241)
    fine.limits=NATURAL
    close,_,face=solve_3pl_ml(fine,v)
    if not np.array_equal(face,active) or np.max(abs(close-v))>1e-3:
        raise ValueError(NODES_REFUSAL)
    _repeat_audit(e,v,fine,close,active)


def _repeat_audit(e,v,fine,close,active):
    """Curvature audit at the finer solution; in the interior also the relative agreement of the standard errors."""
    if active.any():
        audit_face(fine,close,active)
    else:
        audit(fine,close)
        se=[np.sqrt(np.diag(np.linalg.inv(engine(point,True)[3]))) for engine,point in ((e,v),(fine,close))]
        if not np.max(abs(se[1]/se[0]-1))<=1e-3:
            raise ValueError(NODES_REFUSAL)


def solve_trapezoid(x,case,start):
    """Refine the rule until its proved error at the solution is below TRAPEZOID_LIMIT, then repeat from a neutral start and a finer rule.
    The finer solution passes the same curvature audit and, inside the space, repeats the standard errors within 1e-3 as in confirm."""
    def climb(v):
        for step in (1/16,1/32,1/64,1/128):
            e=Engine(x,case,"ML").trapezoid(step);e.limits=NATURAL
            v,steps,active=solve_3pl_ml(e,v);error=e.quadrature_error(v)
            if error<=TRAPEZOID_LIMIT:
                return e,v,steps,active,error
        raise ValueError(NODES_REFUSAL)
    e,v,steps,active,error=climb(start)
    share=np.nanmean(np.asarray(x,float),axis=0)
    other=climb(np.r_[np.ones(e.J),-np.log(share/(1-share)),np.full(e.J if case=="3PL" else 0,.15)])
    if not np.array_equal(other[3],active) or not np.max(abs(other[1]-v))<=1e-3:
        raise ValueError(NATURAL_REFUSAL)
    fine=Engine(x,case,"ML").trapezoid(e.step/2);fine.limits=NATURAL
    close,_,face=solve_3pl_ml(fine,v)
    if not np.array_equal(face,active) or not np.max(abs(close-v))<=1e-6:
        raise ValueError(NODES_REFUSAL)
    _repeat_audit(e,v,fine,close,face)
    return e,v,steps,active,error


def audit_face(e,v,active):
    """Constrained point only: KKT signs and the unchanged interior checks on the free coordinates. No covariance."""
    free=np.flatnonzero(~active)
    lo,hi=e.limits[e.kind].T
    if (v[free]<=lo[free]+1e-4).any() or (v[free]>=hi[free]-1e-4).any() or (v[active]!=lo[active]).any():
        raise ValueError(REFUSAL)
    ll,obj,g,I=e(v,True)
    F=I[np.ix_(free,free)]
    score=float(np.max(abs(g[free]))/e.N)
    if not np.isfinite([ll,obj]).all() or not score<=1e-9 or not (g[active]<0).all() or not (np.diag(F)>0).all():
        raise ValueError(REFUSAL)
    den=np.sqrt(np.outer(np.diag(F),np.diag(F)))
    ev,scaled=np.linalg.eigvalsh(F),np.linalg.eigvalsh(F/den)
    if min(ev[0],scaled[0])<=0 or max(ev[-1]/ev[0],scaled[-1]/scaled[0])>1e8:
        raise ValueError(REFUSAL)
    mats=[]
    for step in (1e-4,5e-5):
        H=np.empty_like(F)
        for k,i in enumerate(free):
            delta=np.zeros_like(v)
            delta[i]=step*max(1.,abs(v[i]))
            H[:,k]=(e(v-delta)[2]-e(v+delta)[2])[free]/(2*delta[i])
        mats.append(H)
    stability=float(np.max(abs(mats[0]-mats[1])/den))
    identity=float(np.max(abs(F-(4*mats[1]-mats[0])/3)/den))
    if not (stability<=.001 and identity<=.001):
        raise ValueError(REFUSAL)
    return dict(logLik=ll,objective=obj,score=score,condition=float(ev[-1]/ev[0]),stability=stability,identity=identity)


def _binding(out,x):
    import hashlib
    from importlib.metadata import version
    from pathlib import Path
    h=hashlib.sha256(Path(__file__).read_bytes())
    h.update(Path(__file__).with_name("irt_joint_newton.py").read_bytes())
    h.update(out.numeric_review[0])
    h.update(repr(out.numeric_review[1]).encode())
    f=out.fit
    profile=out.masked_profile
    h.update(repr((version("mirt"),out.model,out.estimation,out.engine,out.n_categories,
                   out.n_persons,out.n_items,sorted(out.solver_settings.items()),profile,
                   type(f.model).__name__,f.converged,f.log_likelihood,f.log_posterior,
                   f.n_observations,f.n_parameters,f.n_iterations,f.model.n_factors)).encode())
    for a in (np.asarray(x,float),f.latent_mean,f.latent_covariance,
              *[v for k,v in sorted(f.model.parameters.items())],
              *[v for k,v in sorted(f.model.free_parameter_masks.items())]):
        if a is None:
            h.update(b"None")
            continue
        arr=np.asarray(a)
        h.update(repr((arr.shape,arr.dtype.str)).encode())
        h.update(arr.tobytes())
    return h.digest()


def finish(fit,x,case,estimation,natural=False,trapezoid=False):
    import dataclasses
    if not fit.converged or fit.model.n_factors!=1 or fit.n_observations!=len(x):
        raise ValueError(REFUSAL)
    for a,target in ((fit.latent_mean,[0.]),(fit.latent_covariance,[[1.]])):
        if a is not None and not np.array_equal(a,target):
            raise ValueError(REFUSAL)
    e=Engine(x,case,estimation)
    if natural:
        e.limits=NATURAL
    initial=vector(fit.model,case)
    ll,obj,_=e(initial)
    for a,b in ((ll,fit.log_likelihood),(obj,fit.log_posterior if e.map else fit.log_likelihood)):
        if b is None or not np.isfinite([a,b]).all() or abs(a-b)>1e-6*max(1.,abs(b)):
            raise ValueError("Kütüphane olabilirliği ile hedef uyuşmuyor.")
    active=np.zeros(e.m,bool)
    if trapezoid:
        e,v,steps,active,error=solve_trapezoid(x,case,initial);obj=e(initial)[1]
    elif natural or (case=="3PL" and estimation=="ML"):
        v,steps,active=solve_3pl_ml(e,initial)
        if natural:
            confirm(e,x,v,active)
    else:
        v,steps=solve(e,initial)
    model=fit.model.copy()
    p=expand(v,e.ix)
    model.set_parameters(**{key:p[i].copy() for i,key in enumerate(
        ("discrimination","difficulty","guessing","upper")) if e.ix[i,0]>=0})
    if not np.array_equal(vector(model,case),v):
        raise ValueError(REFUSAL)
    model._is_fitted=True
    r=audit_face(e,v,active) if active.any() else audit(e,v)
    ll,objective=r['logLik'],r['objective']
    if trapezoid:r=dict(r,step=e.step,quadrature_error=error)
    if not np.isfinite([ll,objective]).all() or objective<obj-64*np.finfo(float).eps*max(1.,abs(obj)):
        raise ValueError(REFUSAL)
    fresh=dataclasses.replace(fit,model=model,log_likelihood=ll,n_parameters=e.m,
        log_posterior=objective if e.map else None, aic=2*e.m-2*ll,bic=e.m*np.log(len(x))-2*ll,
        standard_errors={},vcov=None,vcov_labels=None,se_method=None,refit_recipe=None,
        n_iterations=fit.n_iterations+steps,converged=True)
    return fresh,steps,r


def settings(route,review):
    """EM settings of the start, plus the final integration rule when it is not GH61."""
    return dict(SETTINGS,solver=route,**({"final_rule":"trapezoid [-9, 9]","step":review["step"]} if route==TRAPEZOID_VERSION else {}))


def fit_numeric(x,case,estimation,items=None,natural=False,trapezoid=False):
    """trapezoid=True (only with natural) replaces GH61 by a trapezoidal rule with a proved error, under its own label.
    natural=True (2PL and 3PL ML) searches the model's own parameter space instead of the library's limits."""
    import mirt
    from importlib.metadata import version
    from mirt.estimation.priors import LogNormalPrior,NormalPrior,default_priors
    from core.irt_python_mirt_adapter import PythonMirtResult
    x=np.asarray(x,float)
    if (version("mirt")!="1.2.0" or x.ndim!=2 or x.shape[1]<3 or np.isinf(x).any()
        or not np.isin(x[np.isfinite(x)],[0,1]).all() or np.count_nonzero(~np.isnan(x).all(1))<30
        or not ((x==0).any(0)&(x==1).any(0)).all()):
        raise ValueError(REFUSAL)
    if type(natural) is not bool or natural and (case,estimation) not in {("2PL","ML"),("3PL","ML")}:
        raise ValueError("Sınır dışı arama yalnız GRM, GPCM, 2PL ve 3PL için ML ile kullanılabilir.")
    if type(trapezoid) is not bool or trapezoid and not natural:
        raise ValueError("Hata sınırı kanıtlanmış integral yalnız sınır dışı aramayla kullanılabilir.")
    partial=bool(np.isnan(x).any())
    model=case.split("_")[0]
    if ((case,estimation) not in (MASKED if partial else COMPLETE)
        or (partial and tuple(x.shape)==REGISTERED[model])):
        raise ValueError(REFUSAL)
    names=tuple(map(str,items)) if items is not None else None
    if names is None or len(names)!=x.shape[1] or len(set(names))!=len(names):
        raise ValueError(REFUSAL)
    kwargs=dict(priors=None,compute_standard_errors=False)
    if case=="1PL_common":
        kwargs["constraints"]=[dict(parameter="discrimination",items=list(range(x.shape[1])))]
    if estimation=="MAP":
        # The priors of the existing complete and registered masked MAP routes.
        kwargs["priors"]=({"difficulty":NormalPrior(mu=0,sigma=2)} if case=="1PL_fixed" else default_priors(case)
                          if case in ("3PL","4PL") else {"discrimination":LogNormalPrior(mu=0,sigma=.5)})
    fit=mirt.fit_mirt(x,model="2PL" if case=="1PL_common" else model,**SETTINGS,**kwargs)
    fresh,steps,r=finish(fit,x,case,estimation,natural,trapezoid)
    route=TRAPEZOID_VERSION if trapezoid else NATURAL_VERSION if natural else VERSION
    out=PythonMirtResult("python_mirt",model,*x.shape,None,fresh,estimation=estimation,
          solver_settings=settings(route,r),scientific_status="Numerical curvature only")
    out.masked_profile=dict(case=case,common=case=="1PL_common",steps=steps,solver=route,
                            partial=partial,names=names)
    covariance=r.pop("covariance",None)          # absent on a c=0 face: no standard error, no covariance
    if covariance is None:
        out.masked_profile["boundary"]=tuple(names[j] for j in np.flatnonzero(fresh.model.parameters["guessing"]==0))
    if trapezoid:
        out.masked_profile["trapezoid"]=r["step"]
    if natural:
        ix=layout(case,x.shape[1])
        kind=np.array([h for h in range(4) for _ in ix[h][ix[h]>=0]])
        v=vector(fresh.model,case)
        low,high=BOX[kind].T
        out.masked_profile.update(natural=True,outside=tuple(names[i%x.shape[1]] for i in np.flatnonzero(
            ((v<=low+1e-4)&(kind!=2))|(v>=high-1e-4))))
    out.numeric_review=(b"" if covariance is None else covariance.tobytes(),tuple(sorted(r.items())))
    out.numeric_binding=_binding(out,x)
    return out


REGISTERED={"1PL":(1000,10),"2PL":(1200,10),"3PL":(3000,12),"4PL":(3000,12)}


def verified(out,x,items=None):
    cfg=out.masked_profile
    route=TRAPEZOID_VERSION if cfg.get("trapezoid") else NATURAL_VERSION if cfg.get("natural") else VERSION
    if (not hasattr(out,"numeric_review") or cfg.get("solver")!=route
        or out.solver_settings!=settings(route,dict(out.numeric_review[1]))
        or getattr(out,"numeric_binding",None)!=_binding(out,x)
        or (items is not None and cfg["names"] is not None and tuple(map(str,items))!=cfg["names"])):
        raise ValueError(REFUSAL)
    return cfg["case"]


def tables(out,x,items):
    import pandas as pd
    case=verified(out,x,items)
    ix=layout(case,out.n_items)
    names=list(map(str,items))
    if len(names)!=out.n_items or len(set(names))!=out.n_items:
        raise ValueError(REFUSAL)
    v=vector(out.fit.model,case)
    r=dict(out.numeric_review[1])
    labels=[None]*len(v)
    for h,q in enumerate("abcd"):
        for j,i in enumerate(ix[h]):
            if i>=0:
                labels[i]="Ortak:a" if case=="1PL_common" and h==0 else f"{names[j]}:{q}"
    if len(set(labels))!=len(v):
        raise ValueError(REFUSAL)
    face=out.masked_profile.get("boundary")
    if face:
        note="Sınır noktası: en az bir maddede c = 0. Kısıtlı ML nokta kestirimi doğrulandı. Sınırda olağan bilgi kuramı geçerli değildir; standart hata ve kovaryans verilmez."
        return dict(tables={"Madde_Kestirimleri":pd.DataFrame({"Parametre":labels,"Kestirim":v})},
                    metadata=dict(LogLik=r["logLik"],Amaç=r["objective"],KKT_N=r["score"],Koşul=r["condition"],
                        Belirsizlik="WITHHELD",Neden=note,Kestirim_yolu=out.masked_profile["solver"],Newton=out.masked_profile["steps"],
                        **({"İntegral":"Yamuk kuralı","İntegral adımı":r["step"],"LogL integral hata sınırı":r["quadrature_error"]} if "step" in r else {}),
                        **({"Kütüphane_sınırı_dışı":", ".join(dict.fromkeys(out.masked_profile["outside"]))}
                           if out.masked_profile.get("outside") else {})))
    C=np.frombuffer(out.numeric_review[0],dtype=float).reshape(len(v),len(v))
    field="Posterior eğrilik SS" if out.estimation=="MAP" else "Gözlenen bilgi eğrilik SS"
    t=pd.DataFrame({"Parametre":labels,"Kestirim":v,field:np.sqrt(np.diag(C))})
    matrix=pd.DataFrame(C,index=labels,columns=labels).rename_axis("Parametre").reset_index()
    return dict(tables={"Madde_Egrilik_SS":t,"Ortak_Kovaryans":matrix},
                metadata=dict(LogLik=r["logLik"],Amaç=r["objective"],KKT_N=r["score"],
                    Koşul=r["condition"],Kararlılık=r["stability"],Louis=r["identity"],
                    Kestirim_yolu=out.masked_profile["solver"],Newton=out.masked_profile["steps"],
                        **({"İntegral":"Yamuk kuralı","İntegral adımı":r["step"],"LogL integral hata sınırı":r["quadrature_error"]} if "step" in r else {}),
                        **({"Kütüphane_sınırı_dışı":", ".join(dict.fromkeys(out.masked_profile["outside"]))}
                           if out.masked_profile.get("outside") else {})))
