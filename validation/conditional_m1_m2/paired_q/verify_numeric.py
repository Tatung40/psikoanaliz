from paired import *
from core.joint_dif_physical import base_quadrature, group_value_score
import tempfile
def verify_group(K,values,Y,count,scheme):
    q=61 if scheme=='native' else 201
    z,lw=base_quadrature(q)
    n=len(Y)
    with tempfile.TemporaryDirectory(dir=ROOT) as t:
        f=Path(t)/'request';out=Path(t)/'result'
        np.r_[K,n,q,values[-2:],values[:-2],Y.ravel(),count,z,lw].astype('<f8').tofile(f)
        runR('numeric',f,out)
        v=np.fromfile(out,'<f8')
    ll,score=group_value_score(values,Y,count,str(K)+'PL',scheme,61)
    assert len(v)==1+len(values)+n and np.all(np.isfinite(v))
    dll=abs(v[0]-ll);ds=max(abs(v[1:-n]-score))/sum(count)
    if dll>1e-8 or ds>1e-5:raise ValueError(('R mismatch',dll,ds))
    return v[-n:],dll,ds
if __name__=='__main__':
    # With unit slope, zero difficulty and complementary endpoints, the two extreme patterns are equiprobable.
    Y=np.array([[0.]*12,[1.]*12]);cnt=np.array([1.,1.])
    for K in [3,4]:
        val=np.r_[np.tile([1.,0.,0.,1.][:K],12),0.,1.]
        for method in ['native','common']:
            pr,dl,ds=verify_group(K,val,Y,cnt,method)
            assert abs(pr[0]-pr[1])<1e-10
            print(K,method,dl,ds)
