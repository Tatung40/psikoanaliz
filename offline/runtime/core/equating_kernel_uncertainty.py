"""Independent EG kernel SEE matching kequate1.6.4 plug-in asymptotic covariance.
Conditional on bandwidth; neither exact finite-N CDF sensitivity nor CI coverage.
"""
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
 if eq.get("design","EG")!="EG":raise ValueError("Bağımsız EG deseni gerekli.")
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
