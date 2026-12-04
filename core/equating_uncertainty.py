"""Analytical EG-linear SEE matching equate2.0.9; not a CI-coverage certificate.

Independent evidence: validation/global_output_batch3/SEE_EVIDENCE.json.
Braun/Holland (1982) approximation in equate::eglse, using N-1 sample
variances and the package's skew/kurtosis conventions. Only independent
equivalent groups, raw integer counts, no smoothing; not paired SG or NEAT.
No item calibration, bootstrap, prior, confidence interval, or clipping.
"""
import numpy as np
def eg_linear_see(fx,fy):
 arrays=[]
 for f in(fx,fy):
  f=np.asarray(f,float)
  if f.ndim!=1 or f.size<2 or not np.isfinite(f).all() or np.any(f<0) or np.any(f!=np.floor(f)) or f.sum()<=1:
   raise ValueError("SEE için bağımsız gruplara ait geçerli tam sayı frekansları gerekli.")
  arrays.append(f)
 def stats(f):
  n=f.sum();x=np.arange(len(f));m=(f@x)/n
  v=(f@(x-m)**2)/(n-1)
  if not v>0:raise ValueError("SEE için iki grupta da pozitif puan varyansı gerekli.")
  skew=(f@(x-m)**3)/n/v**1.5;kurt=(f@(x-m)**4)/n/v**2
  return n,m,v,skew,kurt
 x,y=arrays;nx,mx,vx,sx,kx=stats(x);ny,my,vy,sy,ky=stats(y)
 z=(np.arange(len(x))-mx)/np.sqrt(vx)
 variance=vy*(1/nx+1/ny+(sx/nx+sy/ny)*z+((kx-1)/(4*nx)+(ky-1)/(4*ny))*z*z)
 if not np.isfinite(variance).all() or np.any(variance<0):
  raise ValueError("Analitik SEE varyansı geçersiz; kırpma uygulanmadı.")
 return np.sqrt(variance)
