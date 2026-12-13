"""Deterministic raw-probability Jacobians and exact finite-sample enumeration."""
import importlib.util,itertools,math,json,subprocess,sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from flexpyequate import ScoreDistribution as SD,BivariateScoreDistribution as BD,equate
from flexpyequate import _standard_errors as se

def load(path):
    spec=importlib.util.spec_from_file_location('baseline_se',path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod
baseline=load('/tmp/baseline_se.py')
def jac(fn,p):
    return np.column_stack([(fn(p+v*1e-6)-fn(p-v*1e-6))/(2e-6) for v in np.eye(len(p))])
def multinomial(fn,p,n):
    J=jac(fn,p)
    return (J*p)@J.T/n-np.outer(J@p,J@p)/n

x=np.arange(3,dtype=float);p=np.array([.25,.5,.25]);n=6
before=baseline.univariate_moment_covariance(x,p,n,ddof=1,normal=False)
after=se.univariate_moment_covariance(x,p,n,ddof=1,normal=False)
# 28 unordered count vectors, with exact multinomial probabilities.
values=[]
for c0 in range(7):
 for c1 in range(7-c0):
    c2=6-c0-c1
    mass=F(math.factorial(6),math.prod(math.factorial(c) for c in (c0,c1,c2)))*F(1,4)**(c0+c2)*F(1,2)**c1
    mean=F(c1+2*c2,6)
    s2=(F(c1+4*c2)-6*mean*mean)/5
    values.append((mass,s2))
exact=sum(m*v*v for m,v in values)-sum(m*v for m,v in values)**2
assert exact==F(7,120)
assert abs(before[1,1]-.0233333333333333)<1e-14
assert abs(after[1,1]-.06)<1e-14
P=np.array([[.20,.06,.02],[.04,.25,.08],[.03,.10,.22]])
P/=P.sum();z=np.arange(3.)
def moments(flat,d):
    q=flat.reshape(3,3);q=q/q.sum()
    u=q.sum(1)@x;v=q.sum(0)@z
    xx=x-u;zz=z-v;s=n/(n-d)
    return np.array([u,v,s*(q*xx[:,None]**2).sum(),s*(q*xx[:,None]*zz).sum(),s*(q*zz**2).sum()])
records=[]
for ddof in (0,1):
    got=se.moment_covariance(x,z,P,n,ddof=ddof,normal=False)
    want=multinomial(lambda q:moments(q,ddof),P.ravel(),n)
    np.testing.assert_allclose(got,want,rtol=1e-8,atol=1e-10)
    assert np.linalg.eigvalsh(got).min()>=-1e-12
    for normal in (False,True):
        if normal or ddof==0:
            np.testing.assert_array_equal(se.moment_covariance(x,z,P,n,ddof=ddof,normal=normal),
                                          baseline.moment_covariance(x,z,P,n,ddof=ddof,normal=normal))
    # Source normal theory remains Wick covariance of plug-in adjusted moments.
    s=n/(n-ddof);u=x-P.sum(1)@x;v=z-P.sum(0)@z
    a=s*(P*u[:,None]**2).sum();b=s*(P*u[:,None]*v).sum();c=s*(P*v**2).sum()
    normal=se.moment_covariance(x,z,P,n,ddof=ddof,normal=True)
    np.testing.assert_allclose(normal[2:,2:]*n,[[2*a*a,2*a*b,2*b*b],[2*a*b,a*c+b*b,2*b*c],[2*b*b,2*b*c,2*c*c]])
    assert not normal[:2,2:].any()
    records.append(dict(ddof=ddof,max_gap=float(abs(got-want).max())))
# Original function returns a negative variance for a valid symmetric binary table.
bad=baseline.univariate_moment_covariance(np.arange(2.),np.array([.5,.5]),6,ddof=1,normal=False)
good=se.univariate_moment_covariance(np.arange(2.),np.array([.5,.5]),6,ddof=1,normal=False)
assert bad[1,1]<0 and abs(good[1,1])<1e-14

results=[]
def form(p):return SD.from_frequencies(scores=x,frequencies=n*p/p.sum())
def joint(p):return BD.from_frequencies(x_scores=x,y_scores=z,frequencies=n*p.reshape(3,3)/p.sum())
for ddof in (0,1):
 for method in ('mean','linear'):
    a=P.sum(1);b=P.sum(0)
    def fn(q):
        return equate(form(q[:3]),form(q[3:]),method=method,ddof=ddof).equated
    # Independent samples have separate fixed sample sizes and normalized cells.
    J=jac(fn,np.r_[a,b])
    om=np.zeros((6,6))
    for sl,q in [(slice(0,3),a),(slice(3,6),b)]:
        om[sl,sl]=(np.diag(q)-np.outer(q,q))/n
    expected=np.diag(J@om@J.T)
    r=equate(form(a),form(b),method=method,ddof=ddof,standard_error='analytic')
    np.testing.assert_allclose(r.see**2,expected,rtol=1e-8,atol=1e-10)
    for name,params in [('SG',{}),('tucker',{'method':'tucker','synthetic_weight':.4}),
                        ('levine_observed',{'method':'levine_observed','anchor':'external','synthetic_weight':.4}),
                        ('chained_linear',{'method':'chained_linear'})]:
        if name=='SG':
            fun=lambda q:equate(joint(q),method=method,ddof=ddof).equated
            inputs=[joint(P)];options=dict(method=method)
            q=P.ravel();omega=(np.diag(q)-np.outer(q,q))/n
        else:
            q=np.r_[P.ravel(),P[::-1,::-1].ravel()]
            fun=lambda q:equate(joint(q[:9]),joint(q[9:]),ddof=ddof,**params).equated
            inputs=[joint(q[:9]),joint(q[9:])];options=params
            omega=np.zeros((18,18))
            for sl in (slice(0,9),slice(9,18)):
                a=q[sl];omega[sl,sl]=(np.diag(a)-np.outer(a,a))/n
        D=jac(fun,q)
        r=equate(*inputs,ddof=ddof,standard_error='analytic',**options)
        target=np.diag(D@omega@D.T)
        np.testing.assert_allclose(r.see**2,target,rtol=1e-7,atol=1e-9)
        results.append([ddof,method,name,float(abs(r.see**2-target).max())])
# R computes a separate numerical Jacobian of normalized raw probability maps.
np.savetxt('/tmp/P.csv',P,delimiter=',')
subprocess.run(['Rscript','--vanilla',str(Path(__file__).with_name('reference.R'))],check=True)
R=np.loadtxt('/tmp/R.txt')
for d in (0,1):
    np.testing.assert_allclose(se.moment_covariance(x,z,P,n,ddof=d,normal=False).ravel(),
                              R[d],rtol=1e-8,atol=1e-10)
rsee=np.loadtxt('/tmp/equate.txt')
xx=form(np.array([.25,.5,.25]));yy=form(np.array([1.,2.,3.]))
ds,di=se.mean_linear_gradients('linear',xx.mean,xx.variance(ddof=1),yy.variance(ddof=1),single_group=False)
oldOmega=np.zeros((4,4))
oldOmega[:2,:2]=baseline.univariate_moment_covariance(x,xx.probabilities,n,ddof=1,normal=False)
oldOmega[2:,2:]=baseline.univariate_moment_covariance(x,yy.probabilities,n,ddof=1,normal=False)
oldSE=se.quadratic_form_se(x,ds,di,oldOmega)
newSE=equate(xx,yy,method='linear',ddof=1,standard_error='analytic').see
np.testing.assert_allclose(oldSE,rsee,rtol=1e-12,atol=1e-12)
out=dict(R_equate_SE=rsee.tolist(),original_SE=oldSE.tolist(),corrected_SE=newSE.tolist(),baseline=float(before[1,1]),corrected=float(after[1,1]),exact=str(exact),
         exact_decimal=float(exact),baseline_negative=float(bad[1,1]),jacobians=records,downstream=results)
print('MOMENT_EVIDENCE',json.dumps(out));Path('/tmp/results.json').write_text(json.dumps(out,indent=2))
