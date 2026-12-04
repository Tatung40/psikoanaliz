"""Prospective numerical candidates, not production certification."""
import numpy as np
from core import equating_kernel as K
def kernel_eg_see(fx,fy,*,kernel="gaussian",equating=None):
 fs=[]
 for f in (fx,fy):
  f=np.asarray(f,float)
  if f.ndim!=1 or len(f)<2 or not np.isfinite(f).all()or np.any(f<0)or np.any(f!=np.floor(f))or f.sum()<=1:raise ValueError("Geçerli tam sayı frekansları gerekli.")
  fs.append(f)
 fx,fy=fs;N,M=fx.sum(),fy.sum();r,s=fx/N,fy/M
 if kernel not in K.KERNELS:raise ValueError("Desteklenmeyen çekirdek")
 eq=K.kernel_equate("EG",kernel=kernel,r=r,s=s,N=N,M=M)if equating is None else equating
 x=np.arange(len(r));y=np.arange(len(s));t=np.asarray(eq["eqYx"],float)
 if t.shape!=x.shape or not np.isfinite(t).all():raise ValueError("Geçersiz eşdeğer puanlar")
 hx,hy=eq["h"]["hx"],eq["h"]["hy"]
 def derivative(p,v,n,h,points):
  m,var=K.moments(p,v,n)
  if not(var>0 and np.isfinite(h)and h>0):raise ValueError("Pozitif varyans ve bant gerekli.")
  a=K._shrink(var,h,kernel);z=(points[:,None]-a*v-(1-a)*m)/(a*h)
  if kernel=="uniform"and np.any(abs(abs(z)-K.BUNIF)<=1e-10):raise ValueError("Uniform çekirdek düğümünde SEE türevi tanımsız.")
  density=K._k(z,kernel)@p/(a*h)
  if not np.isfinite(density).all()or np.any(density<=0):raise ValueError("SEE için pozitif yoğunluk gerekli.")
  correction=.5*(points[:,None]-m)*(1-a*a)*(v-m)**2/var+(1-a)*v
  D=K._K(z,kernel)-correction*density[:,None]
  U=(np.diag(np.sqrt(p))-np.outer(p,np.sqrt(p)))/np.sqrt(n)
  return D@U,density
 Dx,_=derivative(r,x,N,hx,x);Dy,g=derivative(s,y,M,hy,t)
 see=np.sqrt(np.sum(Dx*Dx,axis=1)+np.sum(Dy*Dy,axis=1))/g
 if not np.isfinite(see).all():raise ValueError("Geçersiz analitik SEE")
 return see
def nominal_g2(responses,theta,probability,*,group_bins=10):
 """Nominal McKinley-Mills grouped G2; no category pooling, df or p-value."""
 x=np.asarray(responses,float);theta=np.asarray(theta,float).reshape(-1)
 if x.ndim!=2 or len(theta)!=len(x)or not np.isfinite(theta).all()or not isinstance(group_bins,int)or group_bins<2:raise ValueError("Geçerli yanıtlar ve sabit gruplama puanları gerekli.")
 observed=np.isfinite(x)
 if np.any(np.isinf(x))or np.any(x[observed]!=np.floor(x[observed])):raise ValueError("Geçersiz kategori kodu")
 order=np.argsort(theta,kind="stable");x=x[order];theta=theta[order];tables=[];stats=[]
 for i in range(x.shape[1]):
  use=np.isfinite(x[:,i]);values=x[use,i].astype(int);z=theta[use];n=len(z)
  if n<group_bins*2:raise ValueError("Gruplama için gözlenen yanıt sayısı yetersiz.")
  groups=np.repeat(np.arange(group_bins),n//group_bins);rem=n%group_bins
  groups=np.r_[np.zeros(rem//2,int),groups,np.full(rem-rem//2,group_bins-1,int)]
  total=0.;rows=[]
  for j in range(group_bins):
   g=groups==j;count=int(g.sum())
   if count<=1:continue
   center=float(z[g].mean());p=np.asarray(probability(np.array([[center]])),float)[0,i]
   if not np.isfinite(p).all()or np.any(p<=0)or abs(p.sum()-1)>1e-10:raise ValueError("Geçersiz nominal olasılıklar; kırpma uygulanmadı.")
   if np.any(values[g]<0)or np.any(values[g]>=len(p)):raise ValueError("Kategori aralığı geçersiz")
   O=np.bincount(values[g],minlength=len(p));E=count*p;positive=O>0
   total+=float(2*np.sum(O[positive]*np.log(O[positive]/E[positive])))
   rows.append(dict(group=j+1,N=count,Observed=O.tolist(),Expected=E.tolist(),theta=center))
  stats.append(total if total!=0 else np.nan);tables.append(rows)
 return np.asarray(stats),tables
