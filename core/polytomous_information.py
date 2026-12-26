"""Full marginal ML information in physical, item-major coordinates."""
import numpy as np
from scipy.special import expit, log_expit, logsumexp


class Refusal(ValueError):
    """Stable code for the first failed gate."""


def require(condition, code):
    if not condition:
        raise Refusal(code)


def coordinates(model, params):
    if model == "NRM":
        s, d = (np.asarray(params[k],float) for k in ("slopes","intercepts"))
        require(np.all(s[:,0]==0) and np.all(d[:,0]==0), "IDENTIFICATION")
        return np.c_[s[:,1:],d[:,1:]]
    b = np.asarray(params["thresholds" if model=="GRM" else "steps"],float)
    a = np.asarray(params["discrimination"],float)
    if model == "PCM":
        require(np.all(a==1), "IDENTIFICATION")
        return b
    return np.c_[a,b]


def terms(model, v, nodes, full=True):
    """Per item log p, score, Hessian. Axes are item, node, category, coordinates."""
    j,k=v.shape
    t=nodes[None,:,None]
    q=len(nodes)
    if model=="NRM":
        s,d=np.split(v,2,axis=1)
        c=s.shape[1]+1
        logits=np.pad(s[:,None]*t+d[:,None],((0,0),(0,0),(1,0)))
        eye=np.eye(c)[:,1:]
        D=np.empty((j,q,c,k))
        D[...,:c-1]=eye*t[...,None]
        D[...,c-1:]=eye
    else:
        variable=model in ("GPCM","GRM")
        scale=model=="RSM"  # last local coordinate is log SD
        b=v[:,int(variable):k-int(scale)]
        a=v[:,None,:1] if variable else 1.
        if scale:
            t=t*np.exp(v[:,None,-1:])
        z=a*(t-b[:,None])
        c=b.shape[1]+1
        B=np.eye(c-1)
        D=np.zeros((*z.shape,k))
        D[...,int(variable):k-int(scale)]=-B*a if not variable else -B*a[...,None]
        if variable:
            D[...,0]=t-b[:,None]
        if scale:
            D[...,-1]=t
        if model=="GRM":
            # log(F(l)-F(r)) = log F(l)+log F(-r)+log(1-exp(r-l)).
            pad=((0,0),(0,0),(0,1))
            L=lambda x:np.pad(x,((0,0),(0,0),(1,0)))
            R=lambda x:np.pad(x,pad)
            gap=a*np.diff(b[:,None],axis=2)
            require(np.all(gap>0),"ORDER")
            logp=L(log_expit(z))+R(log_expit(-z))
            logp[:,:,1:-1]+=np.log(-np.expm1(-gap))
            h=np.zeros_like(logp)
            h[:,:,1:-1]=1/np.expm1(gap)
            left=np.pad(D,((0,0),(0,0),(1,0),(0,0)))
            right=np.pad(D,(*pad,(0,0)))
            u=L(expit(-z))+h
            w=-R(expit(z))-h
            score=u[...,None]*left+w[...,None]*right
            if not full:
                return logp,score,None
            r=expit(z)*expit(-z)
            outer=lambda x:x[...,None]*x[...,None,:]
            H=(-L(r)[...,None,None]*outer(left)-R(r)[...,None,None]*outer(right)
               -(h*(1+h))[...,None,None]*outer(left-right))
            H[...,0,1:]-=u[...,None]*np.eye(c)[:,1:]+w[...,None]*np.eye(c)[:,:-1]
            H[...,1:,0]=H[...,0,1:]
            return logp,score,H
        logits=np.pad(z.cumsum(2),((0,0),(0,0),(1,0)))
        D=np.pad(D.cumsum(2),((0,0),(0,0),(1,0),(0,0)))
    logp=logits-logsumexp(logits,axis=2,keepdims=True)
    p=np.exp(logp)
    score=D-(p[...,None]*D).sum(2,keepdims=True)
    if not full:
        return logp,score,None
    neg=-(score.swapaxes(-1,-2)@(p[...,None]*score))
    H=np.broadcast_to(neg[:,:,None],(*score.shape,k)).copy()
    if model=="GPCM":
        H[...,0,1:]+=score[...,1:]/a[...,None]
        H[...,1:,0]=H[...,0,1:]
    elif model=="RSM":
        H[...,-1,-1]+=score[...,-1]
    return logp,score,H


class Marginal:
    def __init__(self,x,model,c,nodes,weights):
        require(model in ("GRM","GPCM","PCM","NRM","RSM"),"MODEL")
        self.model,self.nodes=model,nodes
        self.lw=np.log(weights)
        self.n,self.j=x.shape
        # All-zero indicator block for a missing response. Blank rows add no information.
        require(np.all(np.isnan(x)|np.isin(x,np.arange(c))),"CATEGORY")
        self.Y=(x[:,:,None]==np.arange(c)).astype(float)
        require(np.all(self.Y.sum(0)>0),"CATEGORY")
        self.flat=self.Y.reshape(len(x),-1)
        self.c=c

    def evaluate(self,v,full=True):
        p,S,H=terms(self.model,v,self.nodes,full)
        n,j,c=self.Y.shape
        k=v.shape[1]
        r=self.flat@p.transpose(0,2,1).reshape(j*c,-1)+self.lw
        den=logsumexp(r,axis=1)
        posterior=np.exp(r-den[:,None])
        weights=(posterior.T@self.flat).reshape(-1,j,c).transpose(1,0,2)
        g=np.einsum('jqc,jqck->jk',weights,S).ravel()
        if not full:
            return g
        # Louis identity. Each node contributes a dense second moment of
        # the conditional score, including every cross-item product.
        mu=np.zeros((n,j*k))
        I=np.zeros((j*k,j*k))
        for i in range(len(self.nodes)):
            score=(self.Y.transpose(1,0,2)@S[:,i]).transpose(1,0,2).reshape(n,-1)
            weighted=posterior[:,i,None]*score
            mu+=weighted
            I-=score.T@weighted
        idx=np.arange(j*k).reshape(j,k)
        I[idx[:,:,None],idx[:,None,:]]-=np.einsum('jqc,jqckl->jkl',weights,H)
        I+=mu.T@mu
        return den.sum(),g,(I+I.T)/2,np.exp(p)


def inverse(I):
    require(np.isfinite(I).all(),"INFORMATION")
    eig=np.linalg.eigvalsh(I)
    require(eig[0]>0,"INFORMATION")
    require(eig[-1]/eig[0]<=1e8,"CONDITION")
    return np.linalg.solve(I,np.eye(len(I))),float(eig[-1]/eig[0])


def audit(obj,v,ll,transform=None):
    value,g,I,prob=obj.evaluate(v)
    require(np.isfinite(value) and abs(value-ll)<=1e-6,"LIKELIHOOD")
    M=np.eye(v.size) if transform is None else transform
    g=M.T@g
    I=M.T@I@M
    residual=max(abs(g))/obj.n
    require(residual<=1e-5,"STATIONARITY")
    V,condition=inverse(I)
    def fd(h):
        cols=[]
        for vec in M.T:
            step=h*max(1.,abs(vec@v.ravel())/(vec@vec))
            dv=vec.reshape(v.shape)*step
            cols.append(M.T@(obj.evaluate(v-dv,False)-obj.evaluate(v+dv,False))/(2*step))
        return np.column_stack(cols)
    A,B=fd(1e-4),fd(5e-5)
    scale=np.sqrt(np.outer(I.diagonal(),I.diagonal()))
    stability=max(np.max(abs(A-B)/scale),np.max(abs(I-(4*B-A)/3)/scale))
    require(stability<=.001,"STABILITY")
    return dict(center=v.ravel(),covariance=V,SE=np.sqrt(V.diagonal()),probability=prob,
                LL=value,condition=condition,score=residual,stability=stability)


def rsm_information(f):
    from core.irt_rsm import _nodes
    require(f["model"]=="RSM" and f["converged"] and not f["at_bound"],"CONVERGENCE")
    j,c=f["k"],f["C"]
    z,lw=_nodes(f["points"])
    free=f["identification"]=="rasch"
    v=np.c_[f["steps"],np.full(j,np.log(f["sd"]))]
    M=np.zeros((j,c,j+c-2+int(free)))
    M[:,:-1,:j]=np.eye(j)[:,None]
    M[:,:-2,j:j+c-2]=np.eye(c-2)
    M[:,-2,j:j+c-2]=-1
    if free:
        M[:,-1,-1]=1
    obj=Marginal(np.where(f["obs"],f["x"],np.nan),"RSM",c,z,np.exp(lw))
    return audit(obj,v,f["loglik"],M.reshape(j*c,-1))

def layout(model,c):
    if model=="NRM":
        return [(key,i) for key in ("slopes","intercepts") for i in range(1,c)]
    return ([] if model=="PCM" else [("discrimination",0)])+[
        ("thresholds" if model=="GRM" else "steps",i) for i in range(c-1)]


def physical(outcome,x):
    """Audit a single existing fit. Never optimize or change its data."""
    from importlib.metadata import version
    fit=outcome.fit
    model=outcome.model
    m=fit.model
    cfg=outcome.solver_settings
    x=np.asarray(x,float)
    c=outcome.n_categories
    n,j=x.shape
    require(version("mirt")=="1.2.0" and outcome.engine=="python_mirt"
            and model in ("GRM","PCM","GPCM","NRM") and model==m.model_name
            and outcome.estimation=="ML" and m.n_factors==1,"MODEL")
    require((n,j)==(outcome.n_persons,outcome.n_items) and j==m.n_items
            and np.all(np.asarray(m.n_categories)==c)
            and bool(np.isnan(x).any())==bool(getattr(outcome,'masked_profile',None)),"DATA")
    require(fit.converged,"CONVERGENCE")
    require(cfg in [dict(max_iter=z,tol=1e-8,n_quadpts=61) for z in (1000,5000)],"PRECISION")
    for name,expected in (("latent_mean",[0.]),("latent_covariance",[[1.]])):
        value=getattr(fit,name,None)
        require(value is None or np.array_equal(value,expected),"IDENTIFICATION")
    v=coordinates(model,m.parameters)
    fields=layout(model,c)
    require(v.shape==(j,len(fields)) and v.size==fit.n_parameters and np.isfinite(v).all(),"IDENTIFICATION")
    masks=m.free_parameter_masks
    index={}
    offset=0
    for name,value in m.parameters.items():
        mask=np.ones_like(value,dtype=bool)
        if model=="NRM":
            mask[:,0]=False
        if model=="PCM" and name=="discrimination":
            mask[:]=False
        require(np.array_equal(mask,masks[name]),"IDENTIFICATION")
        for item,cat in np.argwhere(mask.reshape(j,-1)):
            index[item,name,cat]=offset
            offset+=1
    require(offset==v.size,"IDENTIFICATION")
    if model=="NRM":
        require(abs(v[:,:c-1]).max()<4.9999 and abs(v[:,c-1:]).max()<5.9999,"WALL")
    else:
        require(model=="PCM" or np.all((v[:,0]>.1001)&(v[:,0]<4.9999)),"WALL")
        require(abs(v[:,int(model!="PCM"):]).max()<5.9999,"WALL")
        require(model!="GRM" or np.all(np.diff(v[:,1:])>1e-4),"ORDER")
    z,w=np.polynomial.hermite.hermgauss(61)
    obj=Marginal(x,model,c,z*np.sqrt(2),w/np.sqrt(np.pi))
    rec=audit(obj,v,fit.log_likelihood)
    actual=np.asarray(m.probability(obj.nodes[:,None]))
    require(actual.shape==(61,j,c) and np.max(abs(actual.transpose(1,0,2)-rec["probability"]))<=1e-10,
            "PROBABILITY")
    if not np.isnan(x).any():
        require(fit.se_method=="oakes" and fit.standard_errors and fit.vcov is not None,"OAKES")
        order=[index[i,key,k] for i in range(j) for key,k in fields]
        V=np.asarray(fit.vcov,float)[np.ix_(order,order)]
        errors=np.array([np.asarray(fit.standard_errors[key]).reshape(j,-1)[i,k]
                         for i in range(j) for key,k in fields])
        require(np.all(errors>0) and np.allclose(np.diag(V),errors**2,rtol=1e-8,atol=1e-12)
                and np.allclose(V,V.T,rtol=0,atol=1e-12),"OAKES")
        inverse(V)
        rec['oakes_gap']=np.max(abs(V-rec['covariance'])/np.outer(errors,errors))
        require(rec['oakes_gap']<=.001 and np.all(abs(rec['SE']-errors)<=1e-5+.001*errors),"OAKES")
    return rec


def slope_intercept(model,v):
    """Forward map to free reference intercepts and its exact full Jacobian."""
    j,k=v.shape
    if model=="NRM":
        return v.copy(),np.eye(v.size)
    free=model!="PCM"
    D=np.eye(k-int(free))
    if model!="GRM":
        D=np.tril(np.ones_like(D))
    result=v.copy()
    J=np.zeros((v.size,v.size))
    for i,row in enumerate(v):
        s=i*k
        T=J[s:s+k,s:s+k]
        a=row[0] if free else 1.
        r=slice(int(free),None)
        result[i,r]=-a*(D@row[r])
        T[r,r]=-a*D
        if free:
            T[0,0]=1.
            T[1:,0]=-D@row[1:]
    return result,J


def rsm_covariance(f):
    """Location, all shared steps (last dependent) and estimated SD, when free."""
    require(f["cov"] is not None,"INFORMATION")
    rec=rsm_information(f)
    old=np.asarray(f["cov"])
    V=rec["covariance"]
    s=np.sqrt(old.diagonal())
    require(old.shape==V.shape and np.all(s>0)
            and np.max(abs(V-old)/np.outer(s,s))<=.001
            and np.all(abs(rec["SE"]-s)<=1e-5+.001*s),"STABILITY")
    # Test definiteness only in free coordinates. The exact sum constraint
    # necessarily makes the displayed all-steps covariance singular.
    j=f["k"]
    last=j+f["C"]-2
    T=np.insert(np.eye(len(V)),last,0.,axis=0)
    T[last,j:last]=-1.
    labels=[f"δ{i+1}" for i in range(j)]+[f"τ{i+1}" for i in range(f["C"]-1)]
    if f['identification']=='rasch':
        T[-1,-1]=f['sd']
        labels.append("σ")
    import pandas as pd
    return pd.DataFrame(T@V@T.T,index=labels,columns=labels).rename_axis("Parametre").reset_index()
