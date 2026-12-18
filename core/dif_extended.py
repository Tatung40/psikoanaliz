"""Separate research scope. Fixed disjoint anchors, complete observations, no decisions."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, root
from scipy.special import expit, log_expit, logsumexp, roots_hermitenorm
from scipy.stats import chi2
from statsmodels.miscmodels.ordinal_model import OrderedModel
import statsmodels.api as sm


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def cmh(y, group, score):
    """General association, fixed margins. Drop last row and column of each table."""
    g, k = group.max()+1, y.max()+1
    u = np.zeros((g-1)*(k-1))
    v = np.zeros((u.size, u.size))
    informative = 0
    for s in np.unique(score):
        mask = score == s
        n = int(mask.sum())
        table = np.bincount(group[mask]*k+y[mask], minlength=g*k).reshape(g, k)
        a, b = table.sum(1)/n, table.sum(0)/n
        if np.count_nonzero(a)<2 or np.count_nonzero(b)<2:
            continue
        def margin(p):
            q = p[:-1]
            return np.diag(q)-np.outer(q,q)
        u += (table-n*np.outer(a,b))[:-1,:-1].ravel()
        v += n*n/(n-1)*np.kron(margin(a),margin(b))
        informative += 1
    require(informative and np.linalg.matrix_rank(v)==len(u), "singular")
    return float(u @ np.linalg.solve(v,u)), len(u), informative


def _ordinal_nll(y, x, params):
    """Exact proportional-odds likelihood in OrderedModel threshold coordinates.

    Use log-CDF identities for internal-category probabilities; include the
    second derivative of each exponential threshold increment.
    """
    p = x.shape[1]
    k = int(y.max()) + 1
    with np.errstate(over="ignore", invalid="ignore"):
        increments = np.exp(params[p+1:])
    if not np.isfinite(increments).all() or np.any(increments <= 0):
        raise ValueError("convergence")
    cuts = np.r_[params[p], params[p] + np.cumsum(increments)]
    require(np.isfinite(cuts).all() and np.all(np.diff(cuts)>0), "convergence")
    nt = len(params)
    jac = np.zeros((k-1, nt))
    jac[:, p] = 1.
    for j in range(1, k-1):
        jac[j, p+1:p+j+1] = increments[:j]
    lin = x @ params[:p]
    total = 0.
    score = np.zeros(nt)
    information = np.zeros((nt, nt))
    for j in range(k):
        mask = y == j
        a = np.column_stack((-x[mask], np.zeros((mask.sum(), k-1))))
        if j < k-1:
            u = cuts[j] - lin[mask]
            v = a + jac[j]
        if j > 0:
            l = cuts[j-1] - lin[mask]
            w = a + jac[j-1]
        if j == 0:
            su = expit(-u)
            total += log_expit(u).sum()
            score += v.T @ su
            information += v.T @ ((expit(u)*su)[:, None]*v)
        elif j == k-1:
            sl = -expit(l)
            total += log_expit(-l).sum()
            score += w.T @ sl
            information += w.T @ ((expit(-l)*(-sl))[:, None]*w)
            idx = np.arange(p+1, p+k-1)
            information[idx, idx] -= sl.sum()*increments
        else:
            gap = increments[j-1]
            denominator = -np.expm1(-gap)
            ratio = np.exp(-gap)/denominator
            su = expit(-u) + ratio
            sl = -expit(l) - ratio
            total += (log_expit(u) + log_expit(-l) + np.log(denominator)).sum()
            score += v.T@su + w.T@sl
            information += v.T @ ((expit(u)*expit(-u))[:, None]*v)
            information += w.T @ ((expit(l)*expit(-l))[:, None]*w)
            information += (np.exp(-gap)/denominator**2)*((v-w).T @ (v-w))
            idx = np.arange(p+1, p+j+1)
            information[idx, idx] -= su.sum()*increments[:j]
            idx = np.arange(p+1, p+j)
            information[idx, idx] -= sl.sum()*increments[:j-1]
    return -float(total), -score, information


def _complete_ordinal(y, x, model, start):
    """Complete a failed near-stationary ordinal fit without accepting a failed solver."""
    n = len(y)
    start = np.asarray(start, dtype=float)
    require(np.isfinite(start).all(), "convergence")
    value, gradient, hessian = _ordinal_nll(y, x, start)
    require(np.isfinite(value) and np.max(abs(gradient))/n < 1e-6, "convergence")
    require(np.linalg.eigvalsh(hessian).min()>0 and np.linalg.cond(hessian)<1e8, "singular")
    ans = root(lambda b: _ordinal_nll(y,x,b)[1]/n, start,
               jac=lambda b: _ordinal_nll(y,x,b)[2]/n, method="hybr",
               options={"xtol":1e-10,"maxfev":300})
    value, gradient, hessian = _ordinal_nll(y,x,ans.x)
    ll = float(model.loglike(ans.x))
    # Match the original likelihood; never accept a materially different floored likelihood.
    require(ans.success and np.isfinite(ll) and np.isfinite(value)
            and abs(ll+value)/n<1e-10 and np.max(abs(gradient))/n<1e-6, "convergence")
    require(np.linalg.eigvalsh(hessian).min()>0 and np.linalg.cond(hessian)<1e8, "singular")
    return ans.x, ll


def regression(y, x):
    require(np.linalg.matrix_rank(np.column_stack((np.ones(len(y)),x)))==x.shape[1]+1, "rank")
    if y.max()==1:
        model = sm.Logit(y, sm.add_constant(x))
        fit = model.fit(method="newton", maxiter=100, disp=False)
    else:
        model = OrderedModel(y, x, distr="logit")
        fit = model.fit(method="bfgs", gtol=1e-9, maxiter=500, disp=False)
    if y.max()>1 and not fit.mle_retvals["converged"]:
        params, ll = _complete_ordinal(y, x, model, fit.params)
        converged = True  # _complete_ordinal requires actual root solver success.
    else:
        params, ll, converged = fit.params, fit.llf, fit.mle_retvals["converged"]
    require(converged and np.isfinite(ll)
            and np.max(np.abs(model.score(params)))/len(y)<1e-6, "convergence")
    info = -model.hessian(params)
    require(np.linalg.eigvalsh(info).min()>0 and np.linalg.cond(info)<1e8, "singular")
    return float(ll)


def latent(y, causes, direct, *, adjusted=False):
    """Marginal Rasch MIMIC. Conditional residual N(0,1), fixed unit loadings.
    Last item alone may have direct effects. Collapse only identical design/response rows.
    """
    n,j = y.shape
    d = causes.shape[1]
    rows, count = np.unique(np.column_stack((y, causes)),axis=0,return_counts=True)
    data, z = rows[:,:j], rows[:,j:]
    nodes, weights = roots_hermitenorm(41)
    logw = np.log(weights/weights.sum())

    def objective(b):
        base = b[:j] + (z @ b[j:j+d])[:,None]
        if direct:
            base[:,-1] += z[:,:direct] @ b[j+d:]
        eta = base[:,None,:]+nodes[None,:,None]
        terms = logw + (data[:,None,:]*eta-np.logaddexp(0.,eta)).sum(2)
        ll = logsumexp(terms,axis=1)
        post = np.exp(terms-ll[:,None])
        resid = count[:,None]*(data-np.einsum("iq,iqj->ij",post,expit(eta)))
        grad = np.r_[resid.sum(0),z.T@resid.sum(1),z[:,:direct].T@resid[:,-1]]
        return -float(count@ll), -grad

    p = j+d+direct
    design = np.zeros((len(data),j,p))
    design[:,:,:j] = np.eye(j)
    design[:,:,j:j+d] = z[:,None,:]
    if direct:
        design[:,-1,j+d:] = z[:,:direct]

    def curvature(b):
        base = b[:j]+(z@b[j:j+d])[:,None]
        if direct:
            base[:,-1] += z[:,:direct]@b[j+d:]
        eta = base[:,None,:]+nodes[None,:,None]
        prob = expit(eta)
        terms = logw+(data[:,None,:]*eta-np.logaddexp(0.,eta)).sum(2)
        post = np.exp(terms-logsumexp(terms,axis=1)[:,None])
        score = np.einsum("iqj,ijp->iqp",data[:,None,:]-prob,design)
        mean = np.einsum("iq,iqp->ip",post,score)
        # Louis identity includes all nuisance/direct cross-information.
        complete = np.einsum("i,iq,iqj,ijp,ijr->pr",
                            count,post,prob*(1-prob),design,design,optimize=True)
        second = np.einsum("i,iq,iqp,iqr->pr",count,post,score,score,optimize=True)
        return complete-second+np.einsum("i,ip,ir->pr",count,mean,mean)

    initial = np.zeros(p)
    step = np.eye(p)*1e-4
    fd = np.array([(objective(initial+e)[0]-objective(initial-e)[0])/2e-4 for e in step])
    require(np.max(abs(fd-objective(initial)[1]))/n<1e-7,"analytic score")
    import logging
    old = minimize(objective,initial,jac=True,method="BFGS",
                   options={"gtol":1e-6,"maxiter":300})
    old_h = curvature(old.x)
    logging.getLogger(__name__).warning("LATENT_BFGS status=%s success=%s message=%s score_per_n=%s eigen_min=%s condition=%s",
        old.status,old.success,str(old.message),np.max(abs(objective(old.x)[1]))/n,
        np.linalg.eigvalsh(old_h).min(),np.linalg.cond(old_h))
    ans = old
    if not old.success or np.max(abs(objective(old.x)[1]))/n>=1e-7:
        if adjusted:
            ans = root(lambda b: objective(b)[1]/n, old.x,
                       jac=lambda b: curvature(b)/n, method="hybr",
                       options={"xtol":1e-10,"maxfev":300})
        else:
            ans = minimize(objective,old.x,jac=True,hess=curvature,method="trust-exact",
                           options={"gtol":1e-6,"maxiter":300})
            if not ans.success or np.max(abs(objective(ans.x)[1]))/n>=1e-7:
                ans = root(lambda b: objective(b)[1]/n, ans.x,
                           jac=lambda b: curvature(b)/n, method="hybr",
                           options={"xtol":1e-10,"maxfev":300})
    value,score = objective(ans.x)
    h = curvature(ans.x)
    numerical = np.column_stack([(objective(ans.x+e)[1]-objective(ans.x-e)[1])/2e-4 for e in step])
    diag = dict(status=int(ans.status),success=bool(ans.success),message=str(ans.message),
                iterations=int(getattr(ans,"nit",ans.nfev)),n=int(n),direct=int(direct),causes=int(d),
                score_per_n=float(np.max(abs(score))/n),
                information_min=float(np.linalg.eigvalsh(h).min()),
                information_condition=float(np.linalg.cond(h)),
                information_fd_gap=float(np.max(abs(h-numerical))),
                initial_gradient_fd_per_n=float(np.max(abs(fd-objective(initial)[1]))/n))
    import logging
    logging.getLogger(__name__).warning("LATENT_DIAGNOSTICS %s",diag)
    require(ans.success and np.isfinite(value) and diag["score_per_n"]<1e-7,"convergence")
    require(np.max(abs(numerical-numerical.T))<1e-5 and
            diag["information_fd_gap"]<1e-5 and diag["information_min"]>0 and
            diag["information_condition"]<1e8,"singular")
    return -value


def analyze(frame, anchors, targets, groups, *, mode="batch", adjust=(), methods=("CMH","LR")):
    """All requested contrasts share one planned Holm family. No participant rows returned."""
    anchors, targets, groups, adjust = map(list,(anchors,targets,groups,adjust))
    require(mode in ("batch","intersection") and groups and targets and anchors, "design")
    cols = anchors+targets+groups+adjust
    require(frame.columns.is_unique and len(set(cols))==len(cols) and set(cols)<=set(frame), "design")
    require(methods and set(methods)<={"CMH","LR","Rasch"} and len(set(methods))==len(methods),"design")
    require(not adjust or "CMH" not in methods, "unadjusted")
    require(not frame[cols].isna().to_numpy().any(), "missing")
    y = frame[anchors+targets].to_numpy(float)
    n = len(y)
    require(n and np.isfinite(y).all() and np.isin(y,np.arange(20)).all(),"coding")
    y = y.astype(int)
    for col in y.T:
        require(col.max()>0 and np.array_equal(np.unique(col),np.arange(col.max()+1)), "coding")
    if "Rasch" in methods:
        require(y.max()==1 and len(anchors)>=3,"binary")
    a = y[:,:len(anchors)]
    score = a.sum(1)
    require(score.std()>0,"rank")
    s = (score-score.mean())/score.std()
    cov = frame[adjust].to_numpy(float)
    if adjust:
        require(np.isfinite(cov).all() and (cov.std(0)>0).all(),"rank")
        cov = (cov-cov.mean(0))/cov.std(0)
    rows = []
    for names in ([groups] if mode=="intersection" else [[g] for g in groups]):
        group, levels = pd.factorize(pd.MultiIndex.from_frame(frame[names]),sort=False)
        counts = np.bincount(group)
        require(2<=len(levels)<=12 and counts.min()>=50,"groups")
        dummy = np.eye(len(levels))[group,1:]
        d = dummy.shape[1]
        causes = np.column_stack((dummy,cov))
        require(np.linalg.matrix_rank(np.column_stack((np.ones(n),causes)))==1+causes.shape[1],"rank")
        for i,item in enumerate(targets):
            response = y[:,len(anchors)+i]
            require(all(len(np.unique(response[group==g]))==response.max()+1
                        for g in range(d+1)),"sparse")

            def emit(method, hypothesis, stat, df, effect=None, strata=None):
                require(np.isfinite(stat) and stat>=0, "convergence")
                rows.append(dict(variable=" × ".join(names),item=item,method=method,
                                 hypothesis=hypothesis,n=n,groups=d+1,min_n=int(counts.min()),
                                 strata=strata,statistic=stat,df=df,delta_R2=effect,
                                 p=float(chi2.sf(stat,df))))

            if "CMH" in methods:
                stat,df,k = cmh(response,group,score)
                emit("CMH","association",stat,df,strata=k)
            if "LR" in methods:
                x0 = np.column_stack((s,cov))
                x1 = np.column_stack((x0,dummy))
                x2 = np.column_stack((x1,s[:,None]*dummy))
                ll = []
                for index, x in enumerate((x0,x1,x2)):
                    try:
                        ll.append(regression(response,x))
                    except ValueError as exc:
                        raise ValueError(f"{exc}: item={item} model=M{index}") from exc
                freq = np.bincount(response)
                denom = -np.expm1(2*(freq@np.log(freq/n))/n)
                for label,l,r in (("uniform",0,1),("nonuniform",1,2),("omnibus",0,2)):
                    lr = 2*(ll[r]-ll[l])
                    effect = np.exp(2*((freq@np.log(freq/n))-ll[l])/n)*(-np.expm1(-lr/n))/denom
                    emit("logit" if response.max()==1 else "ordinal",label,lr,(r-l)*d,float(effect))
            if "Rasch" in methods:
                data = np.column_stack((a,response))
                reduced = latent(data,causes,0,adjusted=bool(adjust))
                full = latent(data,causes,d,adjusted=bool(adjust))
                emit("MIMIC" if adjust else "MG-Rasch","uniform",2*(full-reduced),d)
    # Never drop failures or shrink the family. No inferential decisions.
    out = pd.DataFrame(rows)
    order = np.argsort(out.p.to_numpy(),kind="stable")
    holm = np.empty(len(rows))
    holm[order] = np.minimum(1,np.maximum.accumulate(out.p.to_numpy()[order]*np.arange(len(rows),0,-1)))
    out["holm"] = holm
    return out
