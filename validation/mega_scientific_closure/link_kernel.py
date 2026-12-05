"""Implicit delta method at an ML linking optimum; full form covariance, no placeholders."""
import numpy as np
from scipy.special import expit
from core import equating_irt as I
def unpack(v,J,fixed=False,three=False):
 v=np.asarray(v,float)
 return (np.ones(J),v,np.zeros(J))if fixed else(v[:J],v[J:2*J],v[2*J:]if three else np.zeros(J))
def forms(v,J,fixed=False,three=False):
 a,b,c=unpack(np.asarray(v,float),J,fixed,three)
 return [I.Item("drm",[a[j],b[j],c[j]],f"M{j+1:03}")for j in range(J)]
def gradient(coef,p1,p2,J,method,fixed,three):
 B,A=coef;t,w=I.gauss_normal(30);a,b,c=unpack(p1,J,fixed,three);ay,by,cy=unpack(p2,J,fixed,three)
 s=expit((t[:,None]-B)*a/A-a*b);P=c+(1-c)*s;Y=cy+(1-cy)*expit((t[:,None]-by)*ay)
 z=(1-c)*s*(1-s);dB=-z*a/A;dA=-z*a*(t[:,None]-B)/A**2;diff=P-Y
 if method=="stocking-lord":g=np.array([np.sum(w*diff.sum(1)*dB.sum(1)),np.sum(w*diff.sum(1)*dA.sum(1))])
 else:g=np.array([np.sum(w[:,None]*diff*dB),np.sum(w[:,None]*diff*dA)])
 return g
def covariance(p1,p2,V1,V2,J,method,*,fixed=False,three=False):
 p1,p2=np.asarray(p1,float),np.asarray(p2,float);n=len(p1);V1,V2=np.asarray(V1,float),np.asarray(V2,float)
 if p2.shape!=p1.shape or V1.shape!=(n,n)or V2.shape!=(n,n)or any(not np.isfinite(v).all()for v in(p1,p2,V1,V2)):raise ValueError("Full matched form covariance required")
 for V in(V1,V2):
  if not np.allclose(V,V.T,atol=1e-12,rtol=0)or np.linalg.eigvalsh(V)[0]<=0:raise ValueError("Positive-definite full form covariance required")
 V=np.zeros((2*n,2*n));V[:n,:n]=V1;V[n:,n:]=V2
 if method=="mean (A=1)":
  if not fixed:raise ValueError("Fixed-a identification required")
  A=1.;B=float(np.mean(p2-p1));D=np.zeros((2,2*n));D[1,:n]=-1/J;D[1,n:]=1/J;return dict(A=A,B=B,covariance=D@V@D.T,Jacobian=D,stationarity=0.,stability=0.)
 ax,ay=forms(p1,J,fixed,three),forms(p2,J,fixed,three);t,w=I.gauss_normal(30)
 point=I.characteristic_curve(ax,ay,t,w,method=method,D=1.,fix_A=1. if fixed else None);coef=np.array([point["B"],point["A"]])
 score=float(np.max(abs(gradient(coef,p1,p2,J,method,fixed,three)[:1]if fixed else gradient(coef,p1,p2,J,method,fixed,three))))
 if score>1e-5:raise ValueError("Actual linking objective stationarity failed")
 coords=np.r_[coef,p1,p2]
 def grad(v):return gradient(v[:2],v[2:2+n],v[2+n:],J,method,fixed,three)
 matrices=[]
 for step in(1e-5,5e-6):
  H=np.column_stack([(grad(coords+np.eye(1,len(coords),i)[0]*(step*max(1,abs(coords[i]))))-grad(coords-np.eye(1,len(coords),i)[0]*(step*max(1,abs(coords[i])))))/(2*step*max(1,abs(coords[i])))for i in range(len(coords))])
  if fixed:D=np.vstack((np.zeros(2*n),-H[0,2:]/H[0,0]))
  else:D=(-np.linalg.solve(H[:,:2],H[:,2:]))[[1,0]]
  matrices.append(D@V@D.T)
 C=matrices[-1];s=np.sqrt(np.diag(C));stability=float(np.max(abs(matrices[0]-C)/(s[:,None]*s[None,:])))
 if np.linalg.eigvalsh(C)[0]<=0 or stability>.001:raise ValueError("Link covariance PD/stability gate failed")
 return dict(A=point["A"],B=point["B"],covariance=C,Jacobian=D,stationarity=score,stability=stability)
