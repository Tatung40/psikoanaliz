"""Research-only 2dfadadd. No draws on import or in fixture mode."""
import ast, hashlib, json, os, struct, subprocess, sys, time, inspect
from pathlib import Path
import numpy as np
from stage_a import table,schur
from fisher import I,up,down,at,mm,tr,mid,ab,audit,sym,stack
from metric import project,certify
from core.joint_dif_physical import (PhysicalLikelihood,InformationSession,coefficients_from_fit,
    embedded_h0_chart,efficient_residual,information_metrics)
import mirt
from mirt.multigroup.invariance import InvarianceSpec
ROOT=Path(__file__).resolve().parent
R=Path('C:/Program Files/R/R-4.6.1/bin/Rscript.exe')
def runR(*args):
    return subprocess.check_output([R,'--vanilla',ROOT/'verify.R',*map(str,args)],text=True)
source=ast.parse((ROOT/'core/python_mirt_dif.py').read_bytes())
source.body=[f for f in source.body if isinstance(f,ast.FunctionDef) and f.name in
             ('check_fit','_check_equal','joint_specs','joint_design')]
exec(compile(source,'registered design','exec'))
items=['M'+str(i) for i in range(1,13)]
studied=['M3','M7']
anchors=[i for i in items if i not in studied]
groups=['reference','F1','F2']
design=joint_design(items,anchors,studied,['Omnibus'],groups)[0]
assert design['item']=='M3' and design['H0']==(['M7'],['M7']) and design['H1']==(studied,studied)
def seed(K,r,g,i):
    return b'psikoanaliz/1bac8eb4/U1/null/v1'+struct.pack('>7I',1,K,1,1000,r,g,i)
def cdf(P):
    # First six in high half of array index. Reverse order within halves.
    rev=np.array([int(format(i,'06b')[::-1],2) for i in range(64)])
    ix=(64*rev[:,None]+rev).ravel()
    lo=down(P.l[ix].cumsum()*(1-2**-39)-1e-280)
    hi=up(P.h[ix].cumsum()*(1+2**-39)+1e-280)
    lo[-1]=hi[-1]=1
    assert np.all(np.diff(lo)>0) and np.all(np.diff(hi)>0)
    return lo,hi
def invert(F,raw):
    for k in [16,32,64]:
        a=int.from_bytes(raw[:k],'big'); b=1<<(8*k)
        j=np.searchsorted(F[1],down(a/b),side='right')
        if j<4096 and up((a+1)/b)<F[0][j]:return j
    raise ValueError('CDF ambiguity')
def draw(K,r,path):
    runR('replay',K,r,path)
    out=[]
    for g in range(1,4):
        F=cdf(table(K,g-1,1,1000)[0])
        z=np.array([invert(F,hashlib.shake_256(seed(K,r,g,i)).digest(64)) for i in range(1,1001)])
        assert np.array_equal(z,np.fromfile(str(path)+str(g),'<i4'))
        out.append((z[:,None]>>np.arange(11,-1,-1))&1)
    return np.stack(out)
def fit(K,data,role):
    free=design[role][0]
    idx=[items.index(t) for t in free]
    spec=InvarianceSpec('strict',free_discrimination=idx,free_intercepts=idx)
    return mirt.fit_multigroup(np.vstack(data),np.repeat(groups,data.shape[1]),model=str(K)+'PL',
       invariance=spec,reference_group='reference',n_categories=None,item_names=items,
       max_iter=20000,tol=1e-9,n_quadpts=61)
def point(K,data,co,role):
    return PhysicalLikelihood(str(K)+'PL',dict(zip(groups,data)),co,groups,items,*design[role])
def check(K,data,role,facts,fit):
    facts.update(converged=bool(fit.converged),iterations=int(fit.n_iterations),
        parameters=int(fit.n_parameters),loglik=float(fit.log_likelihood))
    if not fit.converged:return 'nonconvergence'
    check_fit(fit,anchors)
    _check_equal(fit,items,*design[role])
    co=coefficients_from_fit(fit)
    p=point(K,data,co,role)
    assert fit.n_parameters==p.n_parameters==12*K+8+4*(role=='H1')
    facts['coefficients']=co
    bd=p.boundary_diagnostics()
    facts['bounds']=bd
    if not bd['feasible'] or bd['computational_walls']:return 'physical feasibility or wall'
    session=InformationSession(role)
    for method in ('native','common'):
        v=p.kkt(scheme=method)
        facts[method]=[v['loglik'],v['kkt_physical_per_person']]
        if not np.isfinite(facts[method]).all() or v['kkt_physical_per_person']>1e-5:return method+' KKT'
        if method=='native' and abs(v['loglik']-fit.log_likelihood)>1e-5:return 'native mapping'
        blocks=session.group_blocks(p,method)
        metrics=information_metrics(session.assemble(p,blocks))
        facts[method+'_own']=metrics
        if not metrics['regular']:return method+' own information'
        if role=='H0':
            h=point(K,data,co,'H1')
            T=embedded_h0_chart(p,h,'Omnibus','M3')
            mats=session.assemble(h,blocks)
            full=information_metrics(mats)
            facts[method+'_embedded']=full
            if not full['regular']:return method+' embedded information'
            residual=efficient_residual(mats,T)['metrics']
            facts[method+'_residual']=residual
            if not residual['regular']:return method+' residual information'
    return p
def U(f,p,s,a):
    assert sum(f)==s
    v=(p*p).sum()
    V=v-2*(p*p*p).sum()+v*v
    u=I(int(f@(f-1)))/(s*(s-1))-2*(I(f)*p).sum()/s+v
    assert V.l>0
    t=I(3000).log()*I(down(np.sqrt(2*V.l)),up(np.sqrt(2*V.h)))/a
    return u,t
