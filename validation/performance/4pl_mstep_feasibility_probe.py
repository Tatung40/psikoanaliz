import numpy as np, scipy, time, statistics
from scipy.special import expit
from scipy.optimize import minimize, _lbfgsb
# Deterministic sufficient statistics; no sampled responses or MC.
q=np.linspace(-4,4,41); j=np.arange(12)[:,None]; t=np.arange(41)[None,:]
n=20+(3*j+7*t)%37; r=1+(5*j+11*t)%(n-1)
lo=np.array([.2,-4,.01,.51]);hi=np.array([4.,4,.49,.99]);
x0=np.column_stack([1+j[:,0]*.03, (j[:,0]-5)/6, np.full(12,.2),np.full(12,.8)])
# 4PL with analytic gradient and default MAP-shaped priors (not library source).
def fg(X, ids):
 a,b,c,d=X.T[:,:,None]; s=expit(a*(q-b)); p=c+(d-c)*s; h=(d-c)*s*(1-s); N=n[ids];R=r[ids]
 f=-np.sum(R*np.log(p)+(N-R)*np.log1p(-p),axis=1)
 w=-(R/p-(N-R)/(1-p)); g=np.stack([np.sum(w*h*(q-b),axis=1),np.sum(-w*h*a,axis=1),np.sum(w*(1-s),axis=1),np.sum(w*s,axis=1)],axis=1)
 a,b,c,d=X.T
 f+=np.log(a)+2*np.log(a)**2+b*b/8-np.log(c)-7*np.log1p(-c)-7*np.log(d)-np.log1p(-d)
 g+=np.stack([(1+4*np.log(a))/a,b/4,-1/c+7/(1-c),-7/d+1/(1-d)],axis=1)
 return f,g
class State:
 def __init__(self,x):
  self.x=x.copy(); self.f=np.array(0.); self.g=np.zeros(4);self.wa=np.zeros(2*10*4+5*4+11*100+80);self.iwa=np.zeros(12,np.int32);self.task=np.zeros(2,np.int32);self.ln=np.zeros(2,np.int32);self.lsave=np.zeros(4,np.int32);self.isave=np.zeros(44,np.int32);self.dsave=np.zeros(29);self.nit=0;self.trace=[];self.nfev=0
 def step(self):
  _lbfgsb.setulb(10,self.x,lo,hi,np.full(4,2,np.int32),self.f,self.g,1e-12/np.finfo(float).eps,1e-8,self.wa,self.iwa,self.task,self.lsave,self.isave,self.dsave,20,self.ln)
def serial(log=False):
 results=[]
 for i in range(12):
  trace=[]
  def fun(x):
   f,g=fg(x[None,:],np.array([i]));
   if log:trace.append((x.copy(),f[0],g[0].copy()))
   return f[0],g[0]
  z=minimize(fun,x0[i],jac=True,bounds=list(zip(lo,hi)),method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8,'maxiter':200})
  results.append((z.x,z.fun,z.jac,z.nit,z.nfev,z.status,trace))
 return results
def batch(log=False, grouped=True):
 states=[State(x) for x in x0]; active=list(range(12))
 while active:
  req=[]; nxt=[]
  for i in active:
   s=states[i];s.step();code=s.task[0]
   if code==3:req.append(i);nxt.append(i)
   elif code==1:
    s.nit+=1
    if s.nit>=200:s.task[:]=[5,504]
    nxt.append(i)
  if req:
   if grouped:
    f,g=fg(np.stack([states[i].x for i in req]),np.array(req))
   else:
    vals=[fg(states[i].x[None,:],np.array([i])) for i in req]
    f=np.concatenate([v[0] for v in vals]);g=np.concatenate([v[1] for v in vals])
   for k,i in enumerate(req):
    s=states[i];s.f[()]=f[k];s.g[:]=g[k];s.nfev+=1
    if log:s.trace.append((s.x.copy(),f[k],g[k].copy()))
  active=nxt
 return [(s.x,s.f,s.g,s.nit,s.nfev,0 if s.task[0]==4 else 1 if s.nit>=200 else 2,s.trace) for s in states]
def exact(a,b):return np.asarray(a).tobytes()==np.asarray(b).tobytes()
A=serial(True);B=batch(True)
for i,(a,b) in enumerate(zip(A,B)):
 print(i, all(exact(u,v) for u,v in zip(a[:6],b[:6])),len(a[6]),len(b[6]),all(all(exact(u,v) for u,v in zip(x,y)) for x,y in zip(a[6],b[6])) and len(a[6])==len(b[6]),a[5],b[5])
T=[[],[]]
for k in range(9):
 for i in ([0,1] if k%2==0 else [1,0]):
  f=[serial,batch][i];s=time.perf_counter();f();T[i].append(time.perf_counter()-s)
print('versions',scipy.__version__,np.__version__,'evaluations',sum(a[4] for a in A),'median',*[statistics.median(t) for t in T],'ratio',statistics.median(T[0])/statistics.median(T[1]))

C=batch(True,False)
assert all(all(exact(u,v) for u,v in zip(a[:6],b[:6])) and len(a[6])==len(b[6]) and all(all(exact(u,v) for u,v in zip(x,y)) for x,y in zip(a[6],b[6])) for a,b in zip(A,C))
assert all(all(exact(u,v) for u,v in zip(a[:6],b[:6])) and len(a[6])==len(b[6]) and all(all(exact(u,v) for u,v in zip(x,y)) for x,y in zip(a[6],b[6])) for a,b in zip(A,B))
T=[[],[],[]];fs=[serial,lambda:batch(grouped=False),batch]
for k in range(9):
 for i in ([(k+j)%3 for j in range(3)]):
  t0=time.perf_counter();fs[i]();T[i].append(time.perf_counter()-t0)
print('three-way medians',*[statistics.median(t) for t in T])
