"""One row and precision per process. Use retained observed enclosures only."""
import ctypes as c
from python_audit import np, time, sys, rss, json
row,bits=map(int,sys.argv[1:])
assert bits in (80,160) and row in (45,77)
K=3 if row==45 else 4
n=K*12+12
f=c.CDLL('./full_mp.dll').evaluate
f.argtypes=[c.c_int,c.c_int,c.POINTER(c.c_void_p),c.POINTER(c.c_int),c.c_void_p]
f.restype=None
a=[np.fromfile(f'pt{row}_{g}.bin','<f8') for g in range(3)]
ptr=(c.c_void_p*3)(*[x.ctypes.data for x in a])
for x in a:
    y=x[50:].reshape(-1,13)
    assert np.isin(y[:,1:],[0,1]).all()
sizes=(c.c_int*3)(*[(x.size-50)//13 for x in a])
v=np.empty(1+n+n*n)
start=time.process_time()
wall=time.perf_counter()
f(bits,K,ptr,sizes,v.ctypes.data)
result=dict(bits=bits,row=row,cpu=time.process_time()-start,wall=time.perf_counter()-wall,peak=rss())
z=np.load(f'jet{row}.npz')
for key,x in [('ll',v[0]),('s',v[1:n+1]),('h',v[n+1:].reshape(n,n))]:
    lo,hi=z[key]
    result[key]=float(np.max(abs(x-(lo+hi)/2)))
    result[key+'_outside']=int(np.sum((x<lo)|(x>hi)|~np.isfinite(x)))
print(json.dumps(result),flush=True)
assert not any(result[k+'_outside'] for k in ('ll','s','h'))
