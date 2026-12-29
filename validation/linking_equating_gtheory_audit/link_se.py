"""Standard errors of A and B from scratch: own response functions, Gauss-Hermite 30, least squares, numerical Jacobian.

Usage: PYTHONPATH=. python link_se.py 2PL|3PL|GRM|GPCM
"""
import json,sys,numpy as np; from scipy.optimize import least_squares
from core import equating_link_uncertainty as U; from ui.equating_view import _numeric_packet as N
m=sys.argv[1]; X,Y=[N(json.load(open(f'examples/equating/{m}_{f}.json'))) for f in 'XY']; J=len(X['items']); x,y=np.asarray(X['center']),np.asarray(Y['center']); V=np.zeros((2*len(x),)*2); V[:len(x),:len(x)]=X['covariance']; V[len(x):,len(x):]=Y['covariance']
t,w=np.polynomial.hermite_e.hermegauss(30); w=w/w.sum(); s=lambda z:1/(1+np.exp(-z))
def split(v): return [(v[j],v[J+j:J+j+1],v[2*J+j] if m=='3PL' else 0.) for j in range(J)] if m in('2PL','3PL') else [(r[0],r[1:],0.) for r in v.reshape(J,-1)]
def P(a,b,c):
    if m in('2PL','3PL'): return (c+(1-c)*s(a*(t-b[0])))[None]
    if m=='GRM': q=np.vstack([np.ones_like(t),*[s(a*(t-k)) for k in b],np.zeros_like(t)]); return q[:-1]-q[1:]
    z=np.vstack([np.zeros_like(t),np.cumsum([a*(t-k) for k in b],0)]); e=np.exp(z-z.max(0)); return e/e.sum(0)
def link(v,meth,start):
    fx,fy=split(v[:len(x)]),split(v[len(x):]); T=[P(*i) for i in fy]; k=np.arange(1,2) if m in('2PL','3PL') else np.arange(T[0].shape[0])
    def r(u):
        Q=[P(a/u[0],u[0]*b+u[1],c) for a,b,c in fx]
        return np.concatenate([(np.sqrt(w)*(q-p)).ravel() for q,p in zip(Q,T)]) if meth=='haebara' else np.sqrt(w)*sum(k@(q-p) for q,p in zip(Q,T))
    return least_squares(r,start,xtol=1e-15,ftol=1e-15,gtol=1e-15,jac='3-point').x
for meth in('haebara','stocking-lord'):
    tab=list(U.link(X,Y,meth,independent_forms_declared=True)['tables'].values())[0].iloc[0]; v=np.r_[x,y]; u=link(v,meth,(1.,0.)); h=1e-4
    D=np.column_stack([(link(v+h*e,meth,u)-link(v-h*e,meth,u))/(2*h) for e in np.eye(len(v))]); C=D@V@D.T
    print(m,meth,'A,B error %.1e'%max(abs(u-[tab.A,tab.B])),'SE own %.6f %.6f application %.6f %.6f'%(*np.sqrt(np.diag(C)),tab.SE_A,tab.SE_B),'max relative difference %.1e'%max(abs(np.sqrt(np.diag(C))/[tab.SE_A,tab.SE_B]-1)))
