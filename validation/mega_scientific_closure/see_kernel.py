"""Frequency-level SEE only. No calibration, imputation, CI or asymptotic-to-inference promotion."""
import numpy as np
from core import equating_ctt as C,equating_kernel as K
def bootstrap_see(draws,design,type):
 values=[]
 for draw in draws:
  if design=="SG":z=C.single_group(np.asarray(draw["x"],float),type=type)
  elif design=="EG":z=C.equate_groups(np.asarray(draw["x"],float),np.asarray(draw["y"],float),type=type)
  else:raise ValueError("Matched SG/EG frequency draws required")
  values.append(z["yx"])
 a=np.asarray(values,float)
 if len(a)<2 or not np.isfinite(a).all():raise ValueError("Invalid common bootstrap draws")
 return a,np.std(a,axis=0,ddof=1)
def derivative(p,n,h,points):
 v=np.arange(len(p));m,var=K.moments(p,v,n);a=K._shrink(var,h,"gaussian")
 z=(np.asarray(points)[:,None]-a*v-(1-a)*m)/(a*h);g=K._k(z,"gaussian")@p/(a*h)
 if np.any(g<=0)or not np.isfinite(g).all():raise ValueError("Nonpositive density")
 correction=.5*(np.asarray(points)[:,None]-m)*(1-a*a)*(v-m)**2/var+(1-a)*v
 return K._K(z,"gaussian")-correction*g[:,None],g
def _variance(D,p,n):
 # Remove a reference before averaging to retain small differences at large offsets.
 shifted=D-D[:,:1]
 centered=shifted-(shifted@p)[:,None]
 return np.einsum("ri,i,ri->r",centered,p,centered)/n
def kernel_see(design,P,Q=None,*,equating=None):
 P=np.asarray(P,float)
 if P.ndim!=2 or np.any(P<=0)or np.any(P!=np.floor(P)):raise ValueError("Positive integer joint frequencies required for registered saturated reference")
 N=P.sum();p=P/N
 if design=="SG":
  r,s=p.sum(1),p.sum(0);e=K.kernel_equate("SG",P=p,N=N)if equating is None else equating;h=e["h"];t=np.asarray(e["eqYx"]);DX,_=derivative(r,N,h["hx"],np.arange(len(r)));DY,g=derivative(s,N,h["hy"],t)
  xi=np.tile(np.arange(P.shape[0]),P.shape[1]);yi=np.repeat(np.arange(P.shape[1]),P.shape[0]);D=(DX[:,xi]-DY[:,yi])/g[:,None];var=_variance(D,p.ravel(order="F"),N)
 elif design=="NEAT_CE":
  Q=np.asarray(Q,float)
  if Q.ndim!=2 or Q.shape[1]!=P.shape[1]or np.any(Q<=0)or np.any(Q!=np.floor(Q)):raise ValueError("Positive independent NEAT joint counts required")
  M=Q.sum();q=Q/M;r,ap=p.sum(1),p.sum(0);s,aq=q.sum(1),q.sum(0)
  e=K.kernel_equate("NEAT_CE",P=p,Q=q,N=N,M=M)if equating is None else equating;h=e["h"];t=np.asarray(e["eqYx"]);t1=np.asarray(e["eAx"])
  DX,_=derivative(r,N,h["hxP"],np.arange(len(r)));DAp,fap=derivative(ap,N,h["haP"],t1);DAq,faq=derivative(aq,M,h["haQ"],t1);DY,gy=derivative(s,M,h["hyQ"],t)
  xi=np.tile(np.arange(P.shape[0]),P.shape[1]);ai=np.repeat(np.arange(P.shape[1]),P.shape[0]);yi=np.tile(np.arange(Q.shape[0]),Q.shape[1]);bi=np.repeat(np.arange(Q.shape[1]),Q.shape[0])
  DP=(DX[:,xi]-DAp[:,ai])*(faq/fap/gy)[:,None];DQ=(DAq[:,bi]-DY[:,yi])/gy[:,None]
  var=_variance(DP,p.ravel(order="F"),N)+_variance(DQ,q.ravel(order="F"),M)
 else:raise ValueError("Unvalidated design")
 if np.any(var<0)or not np.isfinite(var).all():raise ValueError("Invalid variance, no clipping")
 return e,np.sqrt(var)
