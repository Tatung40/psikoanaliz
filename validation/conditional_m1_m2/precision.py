"""Use one fresh process per precision and grid. Peak working set includes imports."""
from python_audit import I, np, time, ctypes as c, sys, rss, json
f=c.CDLL('./precision.dll').logbound
f.argtypes=[c.c_void_p]+[c.c_int]*5+[c.POINTER(c.c_double)]
bits,k,A=map(int,sys.argv[1:])
assert bits in (80,160) and (k,A) in ((24,12),(32,15))
out={}
for row in (45,77):
    start=time.process_time()
    wall=time.perf_counter()
    ll=I(0)
    for g in range(3):
        a=np.fromfile(f'pt{row}_{g}.bin','<f8')
        data=a[50:].reshape(-1,13)
        assert np.isin(data[:,1:],[0,1]).all()
        v=[]
        for side in (0,1):
            y=c.c_double()
            assert f(a.ctypes.data,len(data),bits,k,A,side,c.byref(y))==1
            v.append(y.value)
        ll=ll+I(*v)
    lo,hi=np.load(f'jet{row}.npz')['ll']
    assert lo<=ll.l<=ll.h<=hi
    out[row]=dict(cpu=time.process_time()-start,wall=time.perf_counter()-wall,ll=ll.pair(),peak_bytes=rss())
print(json.dumps(dict(bits=bits,k=k,A=A,rows=out)),flush=True)
