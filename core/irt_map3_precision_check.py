"""Registered 3PL MAP only. Keep the original stencils alongside analytic information."""
import numpy as np
from scipy.special import expit, softmax

from core.irt_observed_binary import Engine, expand, prior, REFUSAL
from validation.global_output_batch5.joint_kernel import hessian


def differences(engine, center):
    """Reweight the center posterior for one- and two-item stencil displacements."""
    p = expand(center, engine.ix)
    a, b, c, _ = p
    z = (engine.q[:, None]-b)*a
    P = c+(1-c)*expit(z)
    Q = (1-c)*expit(-z)
    W = softmax(engine.Y@np.log(P).T + (engine.O-engine.Y)@np.log(Q).T + engine.lw, axis=1)
    prior0 = prior("3PL", p)[0].sum()
    codes = (engine.O+engine.Y).astype(int)
    # Columns are 0 missing, 1 incorrect and 2 correct.
    base = np.stack((np.ones_like(P), Q, P), axis=2)
    rows = np.arange(len(W))
    cache = {}

    def ratio(j, params):
        key = j, params.tobytes()
        if key not in cache:
            a, b, c = params
            if not (a>0 and 0<c<1):
                raise ValueError(REFUSAL)
            t = (engine.q-b)*a
            cache[key] = np.column_stack((np.ones_like(t), (1-c)*expit(-t),
                                          c+(1-c)*expit(t))) / base[:,j]
        return cache[key]

    def delta(v):
        if np.array_equal(v, center):
            return 0.
        changed = np.unique(np.flatnonzero(v!=center) % engine.J)
        params = v.reshape(3,-1)
        j = changed[0]
        r = ratio(j,params[:,j])
        if len(changed)==1:
            increment = (W@(r-1))[rows,codes[:,j]]
        else:
            assert len(changed)==2
            k = changed[1]
            other = ratio(k,params[:,k])
            cross = (r[:,:,None]*other[:,None,:]).reshape(len(r),9)
            increment = (W@(cross-1))[rows,3*codes[:,j]+codes[:,k]]
        penalty = prior("3PL",expand(v,engine.ix))[0].sum()-prior0
        return engine.f@np.log1p(increment) + penalty
    return delta


def registered(x,v):
    e = Engine(x,"3PL","MAP")
    ll, obj, g, I = e(v,True)
    delta = differences(e,v)
    scores = [max(abs(g))/len(x)]
    for scale in (1e-5,5e-6):
        for i,h in enumerate(scale*np.maximum(abs(v),1.)):
            direction = np.zeros_like(v)
            direction[i] = h
            scores.append(abs(delta(v+direction)-delta(v-direction))/(2*h*len(x)))
    if not np.isfinite(scores).all() or max(scores)>1e-5:
        raise ValueError(REFUSAL)
    A, B = hessian(delta,v,.01), hessian(delta,v,.005)
    old = -(4*B-A)/3
    conditions = []
    for matrix in (old,I):
        ev = np.linalg.eigvalsh(matrix)
        if not (ev[0]>0 and ev[-1]/ev[0]<=1e8):
            raise ValueError(REFUSAL)
        conditions.append(ev[-1]/ev[0])
    ref = np.linalg.inv(old)
    C = np.linalg.inv(I)
    s = np.sqrt(np.diag(ref))
    scale = np.sqrt(np.diag(old))
    stability = np.max(abs(A-B)/np.outer(scale,scale))
    if not (stability<=.001 and np.max(abs(C-ref)/np.outer(s,s))<=1e-5
            and max(abs(np.sqrt(C.diagonal())/s-1))<=1e-5):
        raise ValueError(REFUSAL)
    return dict(preflight=True, common_logLik=ll, common_logPrior=obj-ll, common_objective=obj,
                covariance=C, SE=np.sqrt(np.diag(C)), condition=max(conditions),
                score_per_person=max(scores), information_stability=stability)
